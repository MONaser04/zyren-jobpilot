"""Comprehensive verification suite for multi-source ingestion, dedup, 30d freshness, and newest-day-first priority."""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = WORKSPACE_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from common.ledger import (
    connect,
    consume_daily_source_quota,
    ensure_jobs_columns,
    expire_stale_jobs,
    get_board_last_ingested_map,
    init_schema,
    normalize_posted_at,
    rolling_cutoff_day,
    save_source_discovery_cache,
)
from common.models import JsonCompletionResult, RouterResponse, load_models_config
from common.ratelimit import AtsLimiter, BlockedHostError, BlockedPathError
from draft_letter import DraftLetterResult
from eligibility import run_eligibility_batch
from export_bundle import check_export_guards, export_application_bundle, load_template_spec, resolve_tier_subdir_name
from check_letter import load_facts_map
from ingest_jobs import (
    canonical_title_key,
    ingest_job_records,
    run_ingest_cycle,
)
from maintenance import clean_stale_staging_dirs
from rerank_jobs import rerank_candidates
from run_pipeline import (
    _dry_run_summary,
    _load_pending_approval_bundles,
    _load_stage6_candidates,
    record_approval,
    run_pipeline,
)
from score_jobs import build_profile_query, score_candidates


class _FakeRouter:
    """Minimal deterministic ModelRouter replacement for offline eligibility tests."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload
        self.calls: list[str] = []

    def reset_cycle_health(self) -> None:
        return None

    def complete_json(
        self,
        conn: sqlite3.Connection,
        role: str,
        messages: list[dict[str, str]],
        **_kwargs: Any,
    ) -> JsonCompletionResult:
        _ = (conn, role)
        for msg in messages:
            if msg.get("role") == "user":
                self.calls.append(str(msg.get("content") or ""))
        resp = RouterResponse(
            content=json.dumps(self.payload),
            reasoning_content=None,
            finish_reason="stop",
            model_used="minimaxai/minimax-m3.1-flash",
            primary_model="minimaxai/minimax-m3.1-flash",
            fallback_used=False,
            same_family_degraded=False,
            format_used="json_schema_strict",
            reasoning_used="none",
            usage={"prompt_tokens": 50, "completion_tokens": 30},
            attempts=[],
        )
        return JsonCompletionResult(
            parsed=dict(self.payload),
            violations=[],
            response=resp,
            retry_used=False,
        )


def _today_berlin_strs() -> tuple[str, str, str, str]:
    now = datetime(2026, 11, 17, 10, 0, tzinfo=timezone.utc)
    today = (now).date().isoformat()
    older = (now - timedelta(days=7)).date().isoformat()
    edge_30 = (now - timedelta(days=30)).date().isoformat()
    stale_31 = (now - timedelta(days=31)).date().isoformat()
    return today, older, edge_30, stale_31


class PipelineUpgradeTests(unittest.TestCase):
    def test_rate_limiter_per_host_delays_and_bund_path_block(self) -> None:
        seen_urls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen_urls.append(str(request.url))
            return httpx.Response(200, text="ok")

        limiter = AtsLimiter(transport=httpx.MockTransport(handler))
        try:
            self.assertEqual(limiter.host_min_delays.get("service.bund.de"), 30.0)
            self.assertEqual(limiter.host_min_delays.get("workingstudentjobs.de"), 1.05)
            self.assertEqual(limiter.host_min_delays.get("4dayweek.io"), 1.05)

            with self.assertRaises(BlockedPathError):
                limiter.get("https://www.service.bund.de/Content/DE/Stellen/Suche/Formular.html")
            with self.assertRaises(BlockedHostError):
                limiter.get("https://de.indeed.com/viewjob?jk=123")
            self.assertEqual(seen_urls, [])
        finally:
            limiter.close()

    def test_date_normalization_legacy_migration_and_30d_cutoff(self) -> None:
        today, _older, edge_30, stale_31 = _today_berlin_strs()
        norm_utc, day_utc = normalize_posted_at("2026-11-16 23:30:00 UTC")
        self.assertEqual(day_utc, "2026-11-17")  # 00:30 in Europe/Berlin
        self.assertIsNotNone(norm_utc)

        _norm_rss, day_rss = normalize_posted_at("Wed, 11 Nov 2026 09:30:00 +0100")
        self.assertEqual(day_rss, "2026-11-11")

        epoch = int(datetime(2026, 11, 14, 12, 0, tzinfo=timezone.utc).timestamp())
        _norm_ep, day_ep = normalize_posted_at(epoch)
        self.assertEqual(day_ep, "2026-11-14")

        self.assertEqual(
            rolling_cutoff_day("2026-11-17T10:00:00+00:00", max_age_days=30),
            "2026-10-18",
        )

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy.sqlite"
            conn = connect(db_path=db_path)
            try:
                # Create pre-upgrade jobs table without posted_day to test migration
                conn.executescript(
                    """
                    CREATE TABLE jobs (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        apply_url_key TEXT NOT NULL UNIQUE,
                        apply_url TEXT NOT NULL,
                        title_key TEXT NOT NULL,
                        company TEXT NOT NULL,
                        title TEXT NOT NULL,
                        description TEXT NOT NULL,
                        skills TEXT NOT NULL DEFAULT '',
                        posted_at TEXT,
                        first_seen_at TEXT NOT NULL,
                        closed_at TEXT,
                        origin TEXT NOT NULL,
                        liveness_status INTEGER,
                        liveness_checked_at TEXT,
                        valid_through TEXT
                    );
                    INSERT INTO jobs (apply_url_key, apply_url, title_key, company, title, description, posted_at, first_seen_at, origin)
                    VALUES ('https://example.com/1', 'https://example.com/1', 'k1', 'ACME', 'Werkstudent', 'Python AI in Berlin', '2026-11-12T10:00:00Z', '2026-11-12T11:00:00Z', 'ats');
                    """
                )
                init_schema(conn)
                row = conn.execute("SELECT posted_day FROM jobs WHERE id = 1").fetchone()
                self.assertEqual(row["posted_day"], "2026-11-12")
            finally:
                conn.close()

            # Test ingest_job_records 30-day window & cross-source title_key dedup
            db2 = Path(tmp) / "fresh.sqlite"
            conn2 = connect(db_path=db2)
            try:
                init_schema(conn2)
                desc = (
                    "Werkstudent KI & Python Entwicklung im Team Data Science, remote in Deutschland, "
                    "Bewerbung mit Lebenslauf und kurzen Projekten in Python." * 2
                )
                stats = ingest_job_records(
                    conn2,
                    [
                        {
                            "source_id": "arbeitnow-de",
                            "external_id": "an-1",
                            "company": "Celonis",
                            "title": "Werkstudent AI (m/w/d)",
                            "location": "Remote, Germany",
                            "remote": True,
                            "description": desc,
                            "posted_at": today,
                            "apply_url": "https://www.arbeitnow.com/jobs/celonis-ai",
                            "origin": "arbeitnow",
                        },
                        {
                            # Same company+title with slightly different case/whitespace from Greenhouse -> merge!
                            "source_id": "greenhouse-celonis",
                            "external_id": "gh-1",
                            "company": "celonis ",
                            "title": "  Werkstudent AI (m/w/d) ",
                            "location": "Remote, Germany",
                            "remote": True,
                            "description": desc + " Direct ATS extra team information.",
                            "posted_at": today,
                            "apply_url": "https://boards.greenhouse.io/celonis/jobs/123",
                            "origin": "greenhouse",
                        },
                        {
                            # Exactly 30 days old -> accepted
                            "source_id": "arbeitnow-de",
                            "external_id": "an-30",
                            "company": "EdgeCorp",
                            "title": "Werkstudent Backend",
                            "location": "Remote, Germany",
                            "remote": True,
                            "description": desc,
                            "posted_at": edge_30,
                            "apply_url": "https://example.com/edge30",
                            "origin": "arbeitnow",
                        },
                        {
                            # 31 days old -> rejected at ingestion!
                            "source_id": "arbeitnow-de",
                            "external_id": "an-31",
                            "company": "StaleCorp",
                            "title": "Werkstudent Legacy",
                            "location": "Remote, Germany",
                            "remote": True,
                            "description": desc,
                            "posted_at": stale_31,
                            "apply_url": "https://example.com/stale31",
                            "origin": "arbeitnow",
                        },
                    ],
                    now_iso="2026-11-17T10:00:00+00:00",
                )
                self.assertEqual(stats["dedup_merged"], 1)
                self.assertEqual(stats["stale_posted_rejected"], 1)
                job_rows = conn2.execute("SELECT id, apply_url, origin, posted_day FROM jobs ORDER BY id").fetchall()
                self.assertEqual(len(job_rows), 2)
                # Direct ATS URL should replace aggregator wrapper URL on merge
                self.assertEqual(job_rows[0]["apply_url"], "https://boards.greenhouse.io/celonis/jobs/123")
                self.assertEqual(job_rows[0]["origin"], "greenhouse")
                listings = conn2.execute("SELECT COUNT(*) FROM job_listings WHERE job_id = ?", (job_rows[0]["id"],)).fetchone()[0]
                self.assertEqual(listings, 2)

                # Expire backlog when reference date moves forward by 10 days (so edge_30 becomes 40d old)
                expired_n = expire_stale_jobs(
                    conn2,
                    cutoff_day="2026-11-01",
                    now_iso="2026-12-01T00:00:00+00:00",
                )
                self.assertEqual(expired_n, 1)
            finally:
                conn2.close()

    def test_all_adapters_pre_detail_skip_remotive_quota_and_cdx(self) -> None:
        now_dt = datetime.now(timezone.utc)
        today_str = now_dt.date().isoformat()
        stale_epoch = int((now_dt - timedelta(days=45)).timestamp())
        fresh_epoch = int((now_dt - timedelta(days=1)).timestamp())

        wsj_detail_hits = 0
        gtj_detail_hits = 0
        backinjob_detail_hits = 0
        bund_detail_hits = 0
        sr_pages: list[str] = []
        requested_urls: list[str] = []

        long_de = (
            "Wir suchen einen Werkstudent Software Entwicklung Python & AI (m/w/d), "
            "100% Remote in Deutschland, Deutsch B2 reicht aus, flexible Arbeitszeiten."
        ) * 2

        wsj_jsonld = f"""
        <html><head>
        <script type="application/ld+json">{json.dumps({
            "@type": "JobPosting",
            "title": "Werkstudent AI Systems (m/w/d)",
            "hiringOrganization": {"name": "AlphaAI GmbH"},
            "jobLocationType": "TELECOMMUTE",
            "applicantLocationRequirements": {"name": "Germany"},
            "employmentType": "PART_TIME",
            "datePosted": today_str,
            "description": long_de,
            "url": "https://alpha-ai.de/jobs/1"
        })}</script>
        </head><body></body></html>
        """

        backinjob_jsonld = f"""
        <html><head>
        <script type="application/ld+json">{json.dumps({
            "@type": "JobPosting",
            "title": "Werkstudent Web Design (m/w/d)",
            "hiringOrganization": {"name": "DesignNorth"},
            "jobLocation": {"address": {"addressLocality": "Berlin", "postalCode": "10115", "addressCountry": "DE"}},
            "employmentType": "PART_TIME",
            "datePosted": today_str,
            "description": long_de
        })}</script>
        </head><body></body></html>
        """

        bund_html = f"""
        <html><body><main>
        <h1>Werkstudent IT Support (m/w/d)</h1>
        <p>{long_de} Arbeitsort Berlin.</p>
        </main></body></html>
        """

        personio_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
        <workzag-jobs>
          <position>
            <id>9001</id>
            <name>Werkstudent Data Engineering (m/w/d)</name>
            <subcompany>EuroEnergy GmbH</subcompany>
            <office>Berlin</office>
            <department>Data</department>
            <employmentType>working student</employmentType>
            <schedule>part-time</schedule>
            <keywords>Python, SQL, Remote</keywords>
            <createdAt>{today_str}T09:00:00+01:00</createdAt>
            <jobDescriptions>
              <jobDescription><name>Aufgaben</name><value>&lt;p&gt;{long_de}&lt;/p&gt;</value></jobDescription>
            </jobDescriptions>
          </position>
        </workzag-jobs>
        """

        def transport_handler(request: httpx.Request) -> httpx.Response:
            nonlocal wsj_detail_hits, gtj_detail_hits, backinjob_detail_hits, bund_detail_hits
            url = str(request.url)
            requested_urls.append(url)

            # WorkingStudentJobs
            if "workingstudentjobs.de/api/v1/jobs?city=berlin" in url:
                return httpx.Response(200, json={
                    "data": [{
                        "id": "wsj-1", "slug": "wsj-1-ai",
                        "title": "Werkstudent AI Systems (m/w/d)",
                        "company": {"name": "AlphaAI GmbH"},
                        "location": "Berlin",
                        "working_mode": "Remote",
                        "posted_at": f"{today_str}T08:00:00Z",
                        "url": "/jobs/wsj-1-ai",
                    }],
                    "links": {"next": None},
                })
            if "workingstudentjobs.de/api/v1/jobs?remote=remote" in url:
                return httpx.Response(200, json={
                    "data": [{
                        # Same title/company as AlphaAI above -> should skip second detail hit via in-cycle KnownJobIndex!
                        "id": "wsj-dup", "slug": "wsj-1-ai",
                        "title": "Werkstudent AI Systems (m/w/d)",
                        "company": "AlphaAI GmbH",
                        "location": "Remote, Germany",
                        "posted_at": f"{today_str}T08:00:00Z",
                        "url": "/jobs/wsj-1-ai",
                    }],
                    "links": {"next": None},
                })
            if "workingstudentjobs.de/jobs/wsj-1-ai" in url:
                wsj_detail_hits += 1
                return httpx.Response(200, text=wsj_jsonld)

            # GermanTechJobs
            if "germantechjobs.de/api/jobsLight" in url:
                return httpx.Response(200, json=[
                    {
                        "_id": "gtj-blocked", "jobUrl": "b", "company": "BadCo",
                        "name": "Werkstudent JS (m/w/d)", "actualCity": "Remote",
                        "remoteType": "Remote", "activeFrom": today_str,
                        "redirectJobUrl": "https://de.indeed.com/rc/clk?jk=999",
                    },
                    {
                        "_id": "gtj-ok", "jobUrl": "werkstudent-py", "company": "GoodTech",
                        "name": "Werkstudent Python (m/w/d)", "actualCity": "Remote",
                        "remoteType": "Remote", "activeFrom": today_str,
                        "technologies": ["Python", "Docker"],
                        "redirectJobUrl": "",
                    },
                ])
            if "germantechjobs.de/api/job/gtj-ok" in url:
                gtj_detail_hits += 1
                return httpx.Response(200, json={"description": f"<p>{long_de}</p>"})
            if "germantechjobs.de/api/job/gtj-blocked" in url:
                gtj_detail_hits += 1
                return httpx.Response(200, json={"description": "should never be requested"})

            # 4dayweek
            if "4dayweek.io/api/v2/jobs" in url and "page=1" in url:
                return httpx.Response(200, json={
                    "total": 2,
                    "jobs": [{
                        "id": "fdw-1", "title": "Working Student ML (m/w/d)",
                        "company_name": "FourDay GmbH", "country": "Germany",
                        "work_arrangement": "Remote", "posted_at": f"{today_str}T09:00:00Z",
                        "hours_per_week_min": 16, "hours_per_week_max": 20,
                        "url": "https://4dayweek.io/job/fdw-1",
                        "description": f"<p>{long_de}</p>",
                    }],
                })
            if "4dayweek.io/api/v2/jobs" in url and "page=2" in url:
                return httpx.Response(200, json={"total": 2, "jobs": []})

            # Backinjob RSS + JSON-LD
            if "backinjob.de/rss/" in url:
                rss = f"""<?xml version="1.0" encoding="UTF-8"?>
                <rss version="2.0"><channel>
                  <item>
                    <title>Werkstudent Web Design (m/w/d)</title>
                    <link>https://www.backinjob.de/jobs/design-berlin-1</link>
                    <guid>bij-1</guid>
                    <pubDate>{now_dt.strftime("%a, %d %b %Y %H:%M:%S +0000")}</pubDate>
                    <description>Kurzbeschreibung Berlin...</description>
                  </item>
                </channel></rss>"""
                return httpx.Response(200, text=rss)
            if "backinjob.de/jobs/design-berlin-1" in url:
                backinjob_detail_hits += 1
                return httpx.Response(200, text=backinjob_jsonld)

            # Arbeitnow (unsorted pages!)
            if "arbeitnow.com/api/job-board-api" in url and "page=1" in url:
                return httpx.Response(200, json={
                    "data": [{
                        "slug": "stale-p1", "company_name": "OldGmbH",
                        "title": "Werkstudent Old", "description": long_de,
                        "remote": True, "url": "https://arbeitnow.com/jobs/old",
                        "tags": ["Python"], "job_types": ["Part time"],
                        "location": "Germany", "created_at": stale_epoch,
                    }],
                    "links": {"next": "https://www.arbeitnow.com/api/job-board-api?page=2"},
                })
            if "arbeitnow.com/api/job-board-api" in url and "page=2" in url:
                return httpx.Response(200, json={
                    "data": [{
                        "slug": "fresh-p2", "company_name": "FreshGmbH",
                        "title": "Werkstudent Automation", "description": long_de,
                        "remote": True, "url": "https://arbeitnow.com/jobs/fresh",
                        "tags": ["Python"], "job_types": ["Working student"],
                        "location": "Germany", "created_at": fresh_epoch,
                    }],
                    "links": {"next": None},
                })

            # Himalayas
            if "himalayas.app/jobs/api/search" in url:
                return httpx.Response(200, json={
                    "totalCount": 1,
                    "jobs": [{
                        "title": "Working Student Data (m/w/d)", "companyName": "HimCo",
                        "employmentType": "Part Time", "locationRestrictions": ["Germany"],
                        "categories": ["Data"], "description": f"<p>{long_de}</p>",
                        "pubDate": fresh_epoch, "expiryDate": fresh_epoch + 86400 * 20,
                        "applicationLink": "https://himco.example.com/apply/1",
                        "guid": "https://himalayas.app/jobs/1",
                    }],
                })

            # Jobicy / RemoteOK / WeWorkRemotely / WorkingNomads / Remotive
            if "jobicy.com/api/v2/remote-jobs" in url:
                return httpx.Response(200, json={
                    "jobs": [{
                        "id": 77, "url": "https://jobicy.com/jobs/77",
                        "jobTitle": "Werkstudent Backend Python (m/w/d)",
                        "companyName": "JCo", "jobGeo": "Germany", "jobType": ["Part-time"],
                        "jobIndustry": ["Engineering"], "jobDescription": f"<p>{long_de}</p>",
                        "pubDate": f"{today_str} 10:00:00",
                    }]
                })
            if "remoteok.com/api" in url:
                return httpx.Response(200, json=[
                    {"legal": "RemoteOK notice"},
                    {
                        "id": "rok-1", "position": "Working Student QA (m/w/d)",
                        "company": "ROKCo", "tags": ["qa"], "location": "Germany",
                        "epoch": fresh_epoch, "description": long_de,
                        "url": "https://remoteok.com/l/1", "apply_url": "https://rokco.example.com/apply",
                    },
                ])
            if "weworkremotely.com/remote-jobs.rss" in url:
                wwr_rss = f"""<?xml version="1.0" encoding="UTF-8"?>
                <rss version="2.0"><channel><item>
                  <title>WWRCo: Working Student Design (m/w/d)</title>
                  <link>https://weworkremotely.com/remote-jobs/1</link>
                  <guid>wwr-1</guid>
                  <country>Germany</country>
                  <type>Part-Time</type>
                  <pubDate>{now_dt.strftime("%a, %d %b %Y %H:%M:%S +0000")}</pubDate>
                  <description><![CDATA[<p>{long_de}</p>]]></description>
                </item></channel></rss>"""
                return httpx.Response(200, text=wwr_rss)
            if "workingnomads.com/api/exposed_jobs" in url:
                return httpx.Response(200, json=[{
                    "url": "https://workingnomads.com/jobs/1",
                    "title": "Working Student Cloud (m/w/d)",
                    "company_name": "WNCo",
                    "location": "Germany, Remote",
                    "tags": "cloud,linux",
                    "pub_date": f"{today_str}T07:00:00Z",
                    "description": long_de,
                }])
            if "remotive.com/api/remote-jobs" in url:
                return httpx.Response(200, json={
                    "jobs": [{
                        "id": "rem-1", "url": "https://remotive.com/jobs/1",
                        "title": "Working Student Python API (m/w/d)", "company_name": "RemCo",
                        "job_type": "part_time", "candidate_required_location": "Germany",
                        "publication_date": f"{today_str}T06:00:00",
                        "description": long_de,
                    }]
                })

            # Bund.de RSS + Detail
            if "RSSGenerator_Stellen.xml" in url:
                bund_rss = f"""<?xml version="1.0" encoding="UTF-8"?>
                <rss version="2.0"><channel><item>
                  <title>Werkstudent IT Support (m/w/d)</title>
                  <link>https://www.service.bund.de/IMPORTE/Stellenangebote/123.html#track=feed-jobs</link>
                  <guid>bund-123</guid>
                  <pubDate>{now_dt.strftime("%a, %d %b %Y %H:%M:%S +0000")}</pubDate>
                  <description>Arbeitgeber: Bundesamt IT Ort: Berlin Bewerbungsfrist: 2027-12-31</description>
                </item></channel></rss>"""
                return httpx.Response(200, text=bund_rss)
            if "service.bund.de/IMPORTE/Stellenangebote/123.html" in url:
                bund_detail_hits += 1
                return httpx.Response(200, text=bund_html)

            # Personio / Workable / Recruitee / SmartRecruiters pagination (>50!)
            if "jobs.personio.de/xml" in url:
                return httpx.Response(200, text=personio_xml)
            if "apply.workable.com/api/v1/widget/accounts/" in url:
                return httpx.Response(200, json={
                    "name": "WorkableDE",
                    "jobs": [{
                        "title": "Werkstudent Backend (m/w/d)", "shortcode": "WK1",
                        "employment_type": "Part-time", "telecommuting": True,
                        "country": "Germany", "published_on": today_str,
                        "url": "https://apply.workable.com/j/WK1",
                        "application_url": "https://apply.workable.com/j/WK1/apply",
                        "description": long_de,
                    }],
                })
            if "recruitee.com/api/offers" in url:
                return httpx.Response(200, json={
                    "offers": [{
                        "id": 55, "slug": "ws-rc", "title": "Werkstudent Data (m/w/d)",
                        "location": "Berlin, Deutschland", "remote": False,
                        "published_at": f"{today_str} 12:00:00 UTC",
                        "employment_type_code": "parttime",
                        "careers_url": "https://acme.recruitee.com/o/ws-rc",
                        "description": long_de,
                    }]
                })
            if "api.smartrecruiters.com/v1/companies/BoschGroup/postings/" in url:
                return httpx.Response(200, json={
                    "applyUrl": "https://jobs.smartrecruiters.com/BoschGroup/sr-2",
                    "jobAd": {"sections": {"jobDescription": {"text": f"<p>{long_de}</p>"}}},
                })
            if "api.smartrecruiters.com/v1/companies/BoschGroup/postings" in url:
                sr_pages.append(url)
                if "offset=0" in url:
                    batch = [
                        {
                            "id": f"sr-{i}", "name": f"Senior Role {i}",
                            "location": {"city": "Stuttgart", "country": "de", "remote": False},
                            "releasedDate": f"{today_str}T10:00:00.000Z",
                            "ref": f"https://api.smartrecruiters.com/v1/companies/BoschGroup/postings/sr-{i}",
                        }
                        for i in range(100)
                    ]
                    return httpx.Response(200, json={"totalFound": 101, "limit": 100, "offset": 0, "content": batch})
                return httpx.Response(200, json={
                    "totalFound": 101, "limit": 100, "offset": 100,
                    "content": [{
                        "id": "sr-page2-ws", "name": "Werkstudent KI Robotics (m/w/d)",
                        "location": {"city": "Berlin", "country": "de", "remote": False},
                        "releasedDate": f"{today_str}T10:00:00.000Z",
                        "ref": "https://api.smartrecruiters.com/v1/companies/BoschGroup/postings/sr-page2-ws",
                    }],
                })

            # Common Crawl CDX Discovery
            if "collinfo.json" in url:
                return httpx.Response(200, json=[{"cdx-api": "https://index.commoncrawl.org/CC-MAIN-2026-43-index"}])
            if "CC-MAIN-2026-43-index" in url:
                if "jobs.personio.de" in url:
                    return httpx.Response(200, text=json.dumps({"url": "https://acme-ai.jobs.personio.de/job/1"}) + "\n")
                return httpx.Response(200, text="")

            return httpx.Response(404, text="not found")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            settings_path = tmp_dir / "settings.json"
            db_path = tmp_dir / "test_ingest.sqlite"
            backup_path = tmp_dir / "test_ingest_backup.sqlite"

            base_settings = json.loads((WORKSPACE_ROOT / "config" / "settings.json").read_text(encoding="utf-8"))
            base_settings["atsDiscovery"]["maxBoardsPerCycle"] = 1
            base_settings["atsDiscovery"]["providers"] = ["personio"]
            base_settings["atsDiscovery"]["seedSlugs"] = {}
            base_settings["boards"] = [
                {
                    "id": "wsj", "type": "workingstudentjobs",
                    "url": "https://workingstudentjobs.de/api/v1/jobs?city=berlin",
                    "urls": [
                        "https://workingstudentjobs.de/api/v1/jobs?city=berlin",
                        "https://workingstudentjobs.de/api/v1/jobs?remote=remote",
                    ],
                },
                {
                    "id": "gtj", "type": "germantechjobs",
                    "url": "https://germantechjobs.de/api/jobsLight",
                    "detailBaseUrl": "https://germantechjobs.de/api/job/",
                },
                {"id": "4dw", "type": "4dayweek", "url": "https://4dayweek.io/api/v2/jobs?country=Germany"},
                {"id": "bij", "type": "backinjob", "url": "https://www.backinjob.de/rss/jobs.xml"},
                {"id": "an", "type": "arbeitnow", "url": "https://www.arbeitnow.com/api/job-board-api?page=1"},
                {"id": "him", "type": "himalayas", "url": "https://himalayas.app/jobs/api/search?country=DE&limit=100"},
                {"id": "jobicy", "type": "jobicy", "url": "https://jobicy.com/api/v2/remote-jobs?count=100&geo=germany"},
                {"id": "rok", "type": "remoteok", "url": "https://remoteok.com/api"},
                {"id": "wwr", "type": "weworkremotely", "url": "https://weworkremotely.com/remote-jobs.rss"},
                {"id": "wn", "type": "workingnomads", "url": "https://www.workingnomads.com/api/exposed_jobs/"},
                {"id": "rem", "type": "remotive", "url": "https://remotive.com/api/remote-jobs", "maxDailyRequests": 4, "quotaKey": "remotive"},
                {"id": "bund", "type": "bund", "url": "https://www.service.bund.de/Content/Globals/Functions/RSSFeed/RSSGenerator_Stellen.xml"},
                {"id": "per", "type": "personio", "url": "https://1komma5grad.jobs.personio.de/xml"},
                {"id": "wk", "type": "workable", "url": "https://apply.workable.com/api/v1/widget/accounts/011h?details=true"},
                {"id": "rc", "type": "recruitee", "url": "https://acme.recruitee.com/api/offers/"},
                {
                    "id": "sr", "type": "smartrecruiters",
                    "url": "https://api.smartrecruiters.com/v1/companies/BoschGroup/postings?country=de&limit=50",
                    "detailBaseUrl": "https://api.smartrecruiters.com/v1/companies/BoschGroup/postings/",
                },
            ]
            settings_path.write_text(json.dumps(base_settings), encoding="utf-8")

            summary = run_ingest_cycle(
                db_path=db_path,
                backup_path=backup_path,
                settings_path=settings_path,
                max_details_per_board=10,
                transport=httpx.MockTransport(transport_handler),
                limiter_kwargs={"min_delay_s": 0.0, "max_delay_s": 0.0, "host_min_delays": {}},
            )
            self.assertEqual(wsj_detail_hits, 1)  # Second WSJ query skipped via KnownJobIndex!
            self.assertEqual(gtj_detail_hits, 1)  # Blocked de.indeed.com redirect skipped without detail call!
            self.assertEqual(backinjob_detail_hits, 1)
            self.assertEqual(bund_detail_hits, 1)
            self.assertEqual(len(sr_pages), 2)  # SmartRecruiters paginated >50!
            self.assertTrue(summary["discovery"]["enabled"])
            self.assertIn("acme-ai.jobs.personio.de/xml", [b["url"] for b in summary["boards"] if b.get("url")] or requested_urls[-1])
            self.assertFalse(any("/Content/DE/Stellen/Suche/" in u for u in requested_urls))

            # Second ingest run must skip already-known detail fetches AND enforce Remotive 4/day cap!
            summary2 = run_ingest_cycle(
                db_path=db_path,
                backup_path=backup_path,
                settings_path=settings_path,
                max_details_per_board=10,
                transport=httpx.MockTransport(transport_handler),
                limiter_kwargs={"min_delay_s": 0.0, "max_delay_s": 0.0, "host_min_delays": {}},
            )
            self.assertEqual(wsj_detail_hits, 1)
            self.assertEqual(gtj_detail_hits, 1)
            self.assertEqual(backinjob_detail_hits, 1)
            self.assertEqual(bund_detail_hits, 1)
            self.assertGreater(summary2["stats"]["processed"], 0)

            conn = connect(db_path=db_path)
            try:
                # 2 runs already consumed 2 Remotive slots today -> 2 more allowed, 5th blocked!
                self.assertTrue(consume_daily_source_quota(conn, "remotive", max_requests_per_day=4))
                self.assertTrue(consume_daily_source_quota(conn, "remotive", max_requests_per_day=4))
                self.assertFalse(consume_daily_source_quota(conn, "remotive", max_requests_per_day=4))
            finally:
                conn.close()

    def test_newest_day_first_priority_and_pre_embedding_slicing_across_stages(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_path = tmp_dir / "priority.sqlite"
            backup_path = tmp_dir / "priority_backup.sqlite"
            settings_path = tmp_dir / "settings.json"
            facts_path = tmp_dir / "facts.json"
            facts_path.write_text(
                json.dumps(
                    {
                        "facts_version": 1,
                        "facts": [
                            {"id": "F-1", "text": "Python FastAPI Machine Learning Linux student in Berlin", "confirmed": True, "source": "cv"},
                            {"id": "F-2", "text": "Part-time Werkstudent or HiWi software automation", "confirmed": True, "source": "cv"},
                        ],
                    }
                ),
                encoding="utf-8",
            )

            base_settings = json.loads((WORKSPACE_ROOT / "config" / "settings.json").read_text(encoding="utf-8"))
            base_settings["dailyAiPassCap"] = 25
            base_settings["scoring"]["scoringPoolLimit"] = 2
            settings_path.write_text(json.dumps(base_settings), encoding="utf-8")

            conn = connect(db_path=db_path)
            try:
                init_schema(conn)
                long_desc = (
                    "Studentische Hilfskraft / Werkstudent Python, FastAPI, Machine Learning, "
                    "Linux und Automatisierung in Berlin, Teilzeit flexibel."
                ) * 2
                # Insert:
                # 1) Nov 10 job with older first_seen_at & high rank_attempts=5 (starved!)
                # 2) Unknown posted_day job
                # 3) Nov 17 job (arrived later!)
                # 4) Over-30d stale job (Oct 01)
                rows_to_add = [
                    ("nov10-old", "OldStarvedCo", "HiWi Old Backlog", long_desc, "2026-11-10", "2026-11-10T08:00:00Z", 5),
                    ("unknown-day", "UnknownCo", "Werkstudent Unknown Day", long_desc, None, "2026-11-11T08:00:00Z", 0),
                    ("nov17-new", "NewDayCo", "Werkstudent Brand New", long_desc, "2026-11-17", "2026-11-17T09:00:00Z", 0),
                    ("stale-oct01", "ExpiredCo", "Werkstudent Expired", long_desc, "2026-10-01", "2026-10-02T09:00:00Z", 0),
                ]
                with conn:
                    for key, comp, title, desc, pday, fseen, attempts in rows_to_add:
                        cur = conn.execute(
                            """
                            INSERT INTO jobs (
                                apply_url_key, apply_url, title_key, company, title,
                                description, skills, posted_at, posted_day, first_seen_at, origin
                            ) VALUES (?, ?, ?, ?, ?, ?, '', ?, ?, ?, 'ats')
                            """,
                            (
                                f"https://example.com/{key}",
                                f"https://example.com/{key}",
                                canonical_title_key(comp, title),
                                comp,
                                title,
                                desc,
                                pday,
                                pday,
                                fseen,
                            ),
                        )
                        jid = int(cur.lastrowid)
                        conn.execute(
                            """
                            INSERT INTO rank_state (
                                job_id, rank_fingerprint, score, tier, chunk_count, first_seen_at, rank_attempts
                            ) VALUES (?, '', 1.0, 'P1', 1, ?, ?)
                            """,
                            (jid, fseen, attempts),
                        )
            finally:
                conn.close()

            embedded_texts: list[str] = []

            def fake_embed(_conn: sqlite3.Connection, items: list[str], input_type: str, _model: str) -> list[list[float]]:
                if input_type == "passage":
                    embedded_texts.extend(items)
                return [[0.5, 0.5, 0.5, 0.5] for _ in items]

            res_score = score_candidates(
                db_path=db_path,
                backup_path=backup_path,
                settings_path=settings_path,
                facts_path=facts_path,
                passage_threshold=1,  # Trigger Stage 1!
                top_n_candidates=1,
                pool_limit=2,  # Only newest 2 items (Nov 17 + Nov 10, leaving Unknown behind!) should enter Stage 1!
                embed_fn=fake_embed,
                persist_tiers=True,
            )
            self.assertEqual(res_score["expired_stale_count"], 1)
            self.assertEqual(res_score["deferred_backlog_count"], 1)  # UnknownCo deferred!
            self.assertEqual(res_score["starved_escalated_ids"], [])  # Disabled cross-day jump!
            self.assertEqual(len(res_score["selected"]), 1)
            self.assertEqual(res_score["selected"][0]["posted_day"], "2026-11-17")
            self.assertEqual(res_score["selected"][0]["title"], "Werkstudent Brand New")
            # Confirm embedded texts contain Nov 17 job and NOT stale Oct 01 or deferred UnknownCo
            self.assertTrue(any("Werkstudent Brand New" in t for t in embedded_texts))
            self.assertFalse(any("Unknown" in t for t in embedded_texts))
            self.assertFalse(any("Expired" in t for t in embedded_texts))

            # Verify Stage 5 eligibility + Stage 6 candidate ordering: Nov 17 > Nov 10 > Unknown
            conn = connect(db_path=db_path)
            try:
                with conn:
                    # Give Nov 10 a HIGHER tier/score and older first_seen_at than Nov 17 to prove posted_day DESC wins!
                    conn.execute(
                        "UPDATE rank_state SET tier = 'A', score = 9.9, ranked_at = '2026-11-10T12:00:00Z' WHERE job_id = 1"
                    )
                    conn.execute(
                        "UPDATE rank_state SET tier = 'B', score = 1.5, ranked_at = '2026-11-17T12:00:00Z' WHERE job_id = 3"
                    )
                    conn.execute(
                        "UPDATE rank_state SET tier = 'A', score = 9.9, ranked_at = '2026-11-11T12:00:00Z' WHERE job_id = 2"
                    )
            finally:
                conn.close()

            fake_router = _FakeRouter(
                {
                    "eligibility_verdict": "ELIGIBLE",
                    "disqualifier_quote": None,
                    "reason": "Meets student Python requirement.",
                    "requirements": [
                        {
                            "requirement": "Python",
                            "kind": "must_have",
                            "status": "met",
                            "fact_ids": [],
                            "quote": None,
                        }
                    ],
                }
            )
            eli_res = run_eligibility_batch(
                db_path=db_path,
                backup_path=backup_path,
                facts_path=facts_path,
                settings_path=settings_path,
                tiers=("A", "B"),
                router=fake_router,
            )
            processed_days = [r["job_id"] for r in eli_res["results"]]
            # job_id 3 is Nov 17, job_id 1 is Nov 10, job_id 2 has NULL posted_day!
            self.assertEqual(processed_days, [3, 1, 2])

            conn = connect(db_path=db_path)
            try:
                stage6 = _load_stage6_candidates(conn)
                self.assertEqual([int(r["id"]) for r in stage6], [3, 1, 2])
                # Verify check_export_guards rejects stale >30d job even if loaded directly
                tpl_spec = load_template_spec(WORKSPACE_ROOT / "template" / "cover-letter.template.md")
                facts_by_id = load_facts_map(facts_path)
                fake_draft = DraftLetterResult(
                    job_id=4,
                    language="de",
                    posting_requests_salary=False,
                    slots={"company_name": "ExpiredCo", "job_title": "Werkstudent Expired"},
                    cited_fact_ids=[],
                    gaps=[],
                    gate1={"passed": True, "violations": []},
                    gate1_passed=True,
                    export_blocked=False,
                    flag=None,
                    repair_retry_used=False,
                    json_retry_used=False,
                    model_used="mock",
                    primary_model="mock",
                    fallback_used=False,
                    same_family_degraded=False,
                    approval_required=False,
                    attempts=[],
                    usage={},
                )
                ok_export, reasons, _ = check_export_guards(
                    conn, {"id": 4, "posted_day": "2026-09-01"}, fake_draft,
                    facts_by_id=facts_by_id, template_spec=tpl_spec,
                )
                self.assertFalse(ok_export)
                self.assertTrue(any("posted_day" in r or "closed" in r for r in reasons))
            finally:
                conn.close()

    def test_rerank_candidates_and_dry_run_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_path = tmp_dir / "ledger.sqlite"
            backup_path = tmp_dir / "backup.sqlite"
            settings_path = tmp_dir / "settings.json"
            facts_path = tmp_dir / "facts.json"

            facts_path.write_text(
                json.dumps(
                    {
                        "facts_version": 1,
                        "facts": [
                            {
                                "id": "FACT-1",
                                "text": "Python FastAPI Machine Learning student in Berlin",
                                "confirmed": True,
                                "source": "cv",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            settings_obj = {
                "timezone": "Europe/Berlin",
                "freshness": {"maxAgeDays": 30},
                "scoring": {
                    "topN": 10,
                    "rerankMaxCandidates": 10,
                    "rerankTopK": 10,
                    "rerankThreshold": -10.0,
                    "tierAThreshold": 5.0,
                    "tierBThreshold": 0.1,
                },
                "boards": [{"id": "b1", "type": "remoteok", "url": "https://remoteok.com/api"}],
            }
            settings_path.write_text(json.dumps(settings_obj), encoding="utf-8")

            conn = connect(db_path=db_path)
            try:
                init_schema(conn)
                today_str = datetime.now(timezone.utc).date().isoformat()
                five_days_ago = (datetime.now(timezone.utc) - timedelta(days=5)).date().isoformat()
                stale_40_ago = (datetime.now(timezone.utc) - timedelta(days=40)).date().isoformat()
                with conn:
                    # id 1: 5 days ago (higher initial score, should be ordered AFTER today_str)
                    conn.execute(
                        """
                        INSERT INTO jobs (
                            apply_url_key, apply_url, title_key, company, title,
                            description, skills, posted_at, posted_day, first_seen_at, origin
                        ) VALUES ('k1', 'https://a.example/1', 't1', 'OlderCo', 'Werkstudent Older', 'Python FastAPI backend', '', ?, ?, '2026-10-01T08:00:00Z', 'ats')
                        """,
                        (five_days_ago, five_days_ago),
                    )
                    # id 2: today (lower initial score, newest posted_day -> MUST come first)
                    conn.execute(
                        """
                        INSERT INTO jobs (
                            apply_url_key, apply_url, title_key, company, title,
                            description, skills, posted_at, posted_day, first_seen_at, origin
                        ) VALUES ('k2', 'https://a.example/2', 't2', 'TodayCo', 'Werkstudent Today', 'Python Django backend', '', ?, ?, '2026-10-02T08:00:00Z', 'ats')
                        """,
                        (today_str, today_str),
                    )
                    # id 3: 40 days ago (stale -> should be auto-expired before rerank)
                    conn.execute(
                        """
                        INSERT INTO jobs (
                            apply_url_key, apply_url, title_key, company, title,
                            description, skills, posted_at, posted_day, first_seen_at, origin
                        ) VALUES ('k3', 'https://a.example/3', 't3', 'StaleCo', 'Werkstudent Stale', 'Python Flask backend', '', ?, ?, '2026-10-03T08:00:00Z', 'ats')
                        """,
                        (stale_40_ago, stale_40_ago),
                    )
                    conn.execute(
                        "INSERT INTO rank_state (job_id, score, tier, ranked_at, first_seen_at) VALUES (1, 0.9, 'B', NULL, '2026-10-01T09:00:00Z')"
                    )
                    conn.execute(
                        "INSERT INTO rank_state (job_id, score, tier, ranked_at, first_seen_at) VALUES (2, 0.2, 'B', NULL, '2026-10-02T09:00:00Z')"
                    )
                    conn.execute(
                        "INSERT INTO rank_state (job_id, score, tier, ranked_at, first_seen_at) VALUES (3, 0.99, 'B', NULL, '2026-10-03T09:00:00Z')"
                    )
            finally:
                conn.close()

            reranked_passages: list[str] = []

            def rerank_handler(request: httpx.Request) -> httpx.Response:
                body = json.loads(request.content.decode("utf-8"))
                passages = body.get("passages") or []
                reranked_passages.extend(str(p.get("text") or "") for p in passages)
                rankings = [{"index": i, "logit": 1.0 - 0.1 * i} for i in range(len(passages))]
                return httpx.Response(200, json={"rankings": rankings, "usage": {"prompt_tokens": 42}})

            old_key = os.environ.get("NVIDIA_API_KEY")
            os.environ["NVIDIA_API_KEY"] = "nvapi-test-key"
            try:
                res = rerank_candidates(
                    db_path=db_path,
                    backup_path=backup_path,
                    settings_path=settings_path,
                    facts_path=facts_path,
                    models_path=WORKSPACE_ROOT / "config" / "models.yaml",
                    transport=httpx.MockTransport(rerank_handler),
                    persist=True,
                )
            finally:
                if old_key is None:
                    os.environ.pop("NVIDIA_API_KEY", None)
                else:
                    os.environ["NVIDIA_API_KEY"] = old_key

            self.assertEqual(res["candidate_jobs"], 2)
            self.assertEqual(res["reranked_count"], 2)
            self.assertEqual([int(r["job_id"]) for r in res["results"]], [2, 1])
            # First passage passed to reranker must be today's job (id=2), then 5-day-old job (id=1)
            self.assertEqual(len(reranked_passages), 2)
            self.assertIn("Werkstudent Today", reranked_passages[0])
            self.assertIn("Werkstudent Older", reranked_passages[1])
            self.assertFalse(any("Werkstudent Stale" in txt for txt in reranked_passages))

            conn = connect(db_path=db_path)
            try:
                stale_closed_at = conn.execute("SELECT closed_at FROM jobs WHERE id = 3").fetchone()[0]
                self.assertIsNotNone(stale_closed_at)
            finally:
                conn.close()

            dry = _dry_run_summary(
                effective_mode="approval",
                board_filter=None,
                max_jobs=5,
                db_path=db_path,
                settings=settings_obj,
                facts_path=facts_path,
            )
            self.assertTrue(dry["ok"])
            self.assertTrue(dry["dry_run"])
            self.assertTrue(dry["db_exists"])
            self.assertEqual(dry["db_summary"]["open_jobs"], 2)
            self.assertEqual(dry["db_summary"]["needing_rerank"], 0)
            self.assertGreaterEqual(dry["db_summary"]["tier_ab_pending_eligibility"], 1)
            self.assertEqual(dry["db_summary"]["stage6_pending_export"], 0)

    def test_stage0_per_board_checkpoint_and_cooldown_resume(self) -> None:
        now_dt = datetime.now(timezone.utc)
        today_str = now_dt.date().isoformat()
        hits = {"b1": 0, "b2": 0}
        b2_should_fail = True
        long_desc = (
            "Werkstudent Python & AI Systems (m/w/d), 100% Remote in Germany, "
            "B2 Deutsch ausreichend, bis zu 20 Stunden pro Woche."
        ) * 2

        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if "board1.example" in url:
                hits["b1"] += 1
                return httpx.Response(
                    200,
                    json=[
                        {"legal": "notice"},
                        {
                            "id": "job-b1",
                            "position": "Werkstudent Python B1 (m/w/d)",
                            "company": "AlphaTech GmbH",
                            "location": "Germany",
                            "epoch": int(now_dt.timestamp()),
                            "description": long_desc,
                            "url": "https://board1.example/j1",
                            "apply_url": "https://board1.example/apply/1",
                        },
                    ],
                )
            if "board2.example" in url:
                hits["b2"] += 1
                if b2_should_fail:
                    raise RuntimeError("simulated interruption on board 2")
                return httpx.Response(
                    200,
                    json=[
                        {"legal": "notice"},
                        {
                            "id": "job-b2",
                            "position": "Werkstudent Automation B2 (m/w/d)",
                            "company": "BetaTech GmbH",
                            "location": "Germany",
                            "epoch": int(now_dt.timestamp()),
                            "description": long_desc,
                            "url": "https://board2.example/j2",
                            "apply_url": "https://board2.example/apply/2",
                        },
                    ],
                )
            return httpx.Response(404, text="not found")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_path = tmp_dir / "ckpt.sqlite"
            backup_path = tmp_dir / "ckpt_backup.sqlite"
            settings_path = tmp_dir / "settings.json"
            settings_path.write_text(
                json.dumps(
                    {
                        "timezone": "Europe/Berlin",
                        "freshness": {"maxAgeDays": 30, "ingestCooldownMinutes": 180},
                        "atsDiscovery": {"enabled": False},
                        "boards": [
                            {"id": "b1", "type": "remoteok", "url": "https://board1.example/api"},
                            {"id": "b2", "type": "remoteok", "url": "https://board2.example/api"},
                        ],
                    }
                ),
                encoding="utf-8",
            )

            # Cycle 1: b1 succeeds & persists incrementally; b2 fails transiently (no checkpoint written for b2)
            s1 = run_ingest_cycle(
                db_path=db_path,
                backup_path=backup_path,
                settings_path=settings_path,
                cooldown_minutes=180,
                transport=httpx.MockTransport(handler),
                limiter_kwargs={"min_delay_s": 0.0, "max_delay_s": 0.0, "host_min_delays": {}},
                now_iso=f"{today_str}T08:00:00+00:00",
            )
            self.assertEqual(hits, {"b1": 1, "b2": 1})
            self.assertEqual(s1["boards_executed"], 1)
            self.assertEqual(s1["stats"]["inserted_or_updated"], 1)

            conn = connect(db_path=db_path)
            try:
                ckpt_map = get_board_last_ingested_map(conn)
                self.assertIn("b1", ckpt_map)
                self.assertNotIn("b2", ckpt_map)
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0], 1)
            finally:
                conn.close()

            # Cycle 2 (5 min later): b1 skipped via per-board checkpoint, b2 succeeds!
            b2_should_fail = False
            s2 = run_ingest_cycle(
                db_path=db_path,
                backup_path=backup_path,
                settings_path=settings_path,
                cooldown_minutes=180,
                transport=httpx.MockTransport(handler),
                limiter_kwargs={"min_delay_s": 0.0, "max_delay_s": 0.0, "host_min_delays": {}},
                now_iso=f"{today_str}T08:05:00+00:00",
            )
            self.assertEqual(hits, {"b1": 1, "b2": 2})  # b1 was NOT fetched again!
            self.assertEqual(s2["boards_executed"], 1)
            self.assertEqual(s2["boards_skipped_cooldown"], 1)

            # Cycle 3 (10 min later): whole Stage 0 cycle within cooldown -> 0 HTTP requests!
            s3 = run_ingest_cycle(
                db_path=db_path,
                backup_path=backup_path,
                settings_path=settings_path,
                cooldown_minutes=180,
                transport=httpx.MockTransport(handler),
                limiter_kwargs={"min_delay_s": 0.0, "max_delay_s": 0.0, "host_min_delays": {}},
                now_iso=f"{today_str}T08:10:00+00:00",
            )
            self.assertEqual(hits, {"b1": 1, "b2": 2})
            self.assertEqual(s3["boards_executed"], 0)
            self.assertEqual(s3["boards_skipped_cooldown"], 2)

            # Cycle 4 with force_ingest=True bypasses cooldown cleanly
            s4 = run_ingest_cycle(
                db_path=db_path,
                backup_path=backup_path,
                settings_path=settings_path,
                cooldown_minutes=180,
                force_ingest=True,
                transport=httpx.MockTransport(handler),
                limiter_kwargs={"min_delay_s": 0.0, "max_delay_s": 0.0, "host_min_delays": {}},
                now_iso=f"{today_str}T08:15:00+00:00",
            )
            self.assertEqual(hits, {"b1": 2, "b2": 3})
            self.assertEqual(s4["boards_executed"], 2)

    def test_pending_approval_fast_resume_and_record_approval(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_path = tmp_dir / "resume.sqlite"
            backup_path = tmp_dir / "resume_backup.sqlite"
            out_dir = tmp_dir / "out"
            out_dir.mkdir(parents=True, exist_ok=True)
            settings_path = tmp_dir / "settings.json"
            facts_path = tmp_dir / "facts.json"

            facts_path.write_text(
                json.dumps(
                    {
                        "facts_version": 2,
                        "facts": [
                            {"id": "FACT-1", "text": "Python & C++20", "confirmed": True, "source": "cv"}
                        ],
                    }
                ),
                encoding="utf-8",
            )
            settings_path.write_text(
                json.dumps(
                    {
                        "mode": "approval",
                        "freshness": {
                            "maxAgeDays": 30,
                            "timezone": "Europe/Berlin",
                            "ingestCooldownMinutes": 180,
                        },
                        "atsDiscovery": {"enabled": False},
                        "boards": [
                            {"id": "b1", "type": "remoteok", "url": "https://unreachable.invalid/api"}
                        ],
                    }
                ),
                encoding="utf-8",
            )

            now_utc = datetime.now(timezone.utc)
            today_day = now_utc.date().isoformat()
            older_day = (now_utc - timedelta(days=4)).date().isoformat()
            stale_day = (now_utc - timedelta(days=45)).date().isoformat()

            b1_dir = out_dir / "bundle_1"
            b2_dir = out_dir / "bundle_2"
            b4_dir = out_dir / "bundle_4"
            for d, deg, req_text in (
                (b1_dir, True, "Docker experience"),
                (b2_dir, False, "React basics"),
                (b4_dir, False, "Old role"),
            ):
                d.mkdir(parents=True, exist_ok=True)
                (d / "cover_letter.docx").write_bytes(b"PK\x03\x04fake-docx")
                (d / "check_report.json").write_text(
                    json.dumps({"same_family_degraded": deg, "approval_required": True}),
                    encoding="utf-8",
                )
                (d / "gaps.md").write_text(
                    f"## Missing Requirements / Potential Gaps\n\n- **[nice_to_have]** {req_text} — Not verified.\n",
                    encoding="utf-8",
                )

            conn = connect(db_path=db_path)
            try:
                init_schema(conn)
                # Mark Stage 0 cycle recently completed (inside 180 min cooldown)
                save_source_discovery_cache(
                    conn,
                    "stage0_cycle_state",
                    {"boards_executed": 1},
                    discovered_at=now_utc.isoformat(),
                )
                with conn:
                    # id 1: older pending_approval
                    conn.execute(
                        """
                        INSERT INTO jobs (apply_url_key, apply_url, title_key, company, title, description, posted_at, posted_day, first_seen_at, origin)
                        VALUES ('u1', 'https://ex.com/1', 't1', 'OlderCo', 'Werkstudent Older', 'Remote Germany', ?, ?, ?, 'arbeitnow')
                        """,
                        (older_day, older_day, now_utc.isoformat()),
                    )
                    # id 2: newer pending_approval (today -> must come first!)
                    conn.execute(
                        """
                        INSERT INTO jobs (apply_url_key, apply_url, title_key, company, title, description, posted_at, posted_day, first_seen_at, origin)
                        VALUES ('u2', 'https://ex.com/2', 't2', 'TodayCo', 'Werkstudent Today', 'Remote Germany', ?, ?, ?, 'arbeitnow')
                        """,
                        (today_day, today_day, now_utc.isoformat()),
                    )
                    # id 3: already approved -> excluded
                    conn.execute(
                        """
                        INSERT INTO jobs (apply_url_key, apply_url, title_key, company, title, description, posted_at, posted_day, first_seen_at, origin)
                        VALUES ('u3', 'https://ex.com/3', 't3', 'DoneCo', 'Werkstudent Done', 'Remote Germany', ?, ?, ?, 'arbeitnow')
                        """,
                        (today_day, today_day, now_utc.isoformat()),
                    )
                    # id 4: stale >30d pending_approval -> expired & excluded
                    conn.execute(
                        """
                        INSERT INTO jobs (apply_url_key, apply_url, title_key, company, title, description, posted_at, posted_day, first_seen_at, origin)
                        VALUES ('u4', 'https://ex.com/4', 't4', 'StaleCo', 'Werkstudent Stale', 'Remote Germany', ?, ?, ?, 'arbeitnow')
                        """,
                        (stale_day, stale_day, now_utc.isoformat()),
                    )
                    for jid, tier, verdict, p_dir, status in (
                        (1, "B", "ELIGIBLE", b2_dir / "cover_letter.docx", "pending_approval"),
                        (2, "A", "UNCLEAR", b1_dir / "cover_letter.docx", "pending_approval"),
                        (3, "A", "ELIGIBLE", b1_dir / "cover_letter.docx", "approved"),
                        (4, "A", "ELIGIBLE", b4_dir / "cover_letter.docx", "pending_approval"),
                    ):
                        conn.execute(
                            "INSERT INTO rank_state (job_id, score, tier, ranked_at, first_seen_at) VALUES (?, 0.9, ?, ?, ?)",
                            (jid, tier, now_utc.isoformat(), now_utc.isoformat()),
                        )
                        conn.execute(
                            "INSERT INTO eligibility (job_id, verdict, fingerprint, chunk_count, rank_attempts, updated_at) VALUES (?, ?, 'fp', 1, 1, ?)",
                            (jid, verdict, now_utc.isoformat()),
                        )
                        conn.execute(
                            "INSERT INTO outputs (job_id, kind, path, included, body, status, created_at) VALUES (?, 'letter', ?, 1, '{}', ?, ?)",
                            (jid, str(p_dir), status, now_utc.isoformat()),
                        )

                pending_direct = _load_pending_approval_bundles(conn)
                self.assertEqual([b["job_id"] for b in pending_direct], [2, 1])
                self.assertTrue(pending_direct[0]["same_family_degraded"])
                self.assertIn("Eligibility UNCLEAR", pending_direct[0]["gaps_summary"])
                self.assertIn("Docker experience", pending_direct[0]["gaps_summary"])
            finally:
                conn.close()

            # One-click run_pipeline should fast-resume pending bundles with zero HTTP/LLM calls!
            res1 = run_pipeline(
                mode="approval",
                db_path=db_path,
                backup_path=backup_path,
                out_dir=out_dir,
                settings_path=settings_path,
                facts_path=facts_path,
            )
            self.assertTrue(res1["ok"])
            self.assertTrue(res1["resumed_pending_only"])
            self.assertEqual([b["job_id"] for b in res1["exported_bundles"]], [2, 1])

            # Simulate approving job 2 via record_approval, then re-clicking Execute
            rec_res = record_approval(
                job_id=2,
                decision="approved",
                reason="Looks great",
                db_path=db_path,
                backup_path=backup_path,
            )
            self.assertEqual(rec_res["status"], "approved")

            res2 = run_pipeline(
                mode="approval",
                db_path=db_path,
                backup_path=backup_path,
                out_dir=out_dir,
                settings_path=settings_path,
                facts_path=facts_path,
            )
            self.assertTrue(res2["resumed_pending_only"])
            self.assertEqual([b["job_id"] for b in res2["exported_bundles"]], [1])

    def test_uncapped_market_tier_waves_and_tier_folder_layout(self) -> None:
        class _MultiRoleRouter:
            def __init__(self) -> None:
                self.roles_and_prompts: list[tuple[str, str]] = []
                self.config = load_models_config(WORKSPACE_ROOT / "config" / "models.yaml")

            def reset_cycle_health(self) -> None:
                return None

            def invoke_role(
                self,
                conn: sqlite3.Connection,
                role: str,
                messages: list[dict[str, str]],
                **_kwargs: Any,
            ) -> RouterResponse:
                return self.complete_json(conn, role, messages).response

            def complete_json(
                self,
                conn: sqlite3.Connection,
                role: str,
                messages: list[dict[str, str]],
                **_kwargs: Any,
            ) -> JsonCompletionResult:
                _ = conn
                user_txt = "\n".join(str(m.get("content") or "") for m in messages if m.get("role") == "user")
                self.roles_and_prompts.append((role, user_txt))
                if role == "analyzer":
                    payload: dict[str, Any] = {
                        "eligibility_verdict": "ELIGIBLE",
                        "disqualifier_quote": None,
                        "reason": "Python background confirmed.",
                        "requirements": [
                            {
                                "requirement": "Python",
                                "kind": "must_have",
                                "status": "met",
                                "fact_ids": ["FACT-1"],
                                "quote": None,
                            }
                        ],
                    }
                    model = "minimaxai/minimax-m3.1-flash"
                elif role == "drafter":
                    payload = {
                        "language": "en",
                        "slots": {
                            "company_name": "Target GmbH",
                            "department_name": "Engineering",
                            "contact_person": "Hiring Team",
                            "company_street": "Main St 1",
                            "postal_code": "10115",
                            "city": "Berlin",
                            "current_date": "14.11.2026",
                            "job_title": "Working Student Python Backend",
                            "reference_and_source_line": "Working Student",
                            "salutation": "Dear Hiring Team,",
                            "opening_hook": "As a Master Computer Science student with Python FastAPI experience, I apply here [FACT-1].",
                            "academic_skill_bridge": "My Computer Science background builds on Python and FastAPI backend engineering [FACT-1].",
                            "practical_experience_paragraph": "My practical backend engineering experience centers on Python and FastAPI [FACT-1].",
                            "company_fit_value_paragraph": "This Python and FastAPI backend engineering experience aligns directly [FACT-1].",
                            "closing_availability_and_cta": "I look forward to your response.",
                        },
                        "missing_requirements": [],
                    }
                    model = "minimaxai/minimax-m3.1-flash"
                else:
                    payload = {"passed": True, "violations": [], "summary": "Clean draft."}
                    model = "stepfun-ai/step-3.5-flash"

                resp = RouterResponse(
                    content=json.dumps(payload),
                    reasoning_content=None,
                    finish_reason="stop",
                    model_used=model,
                    primary_model=model,
                    fallback_used=False,
                    same_family_degraded=False,
                    format_used="json_schema_strict",
                    reasoning_used="none",
                    usage={"prompt_tokens": 20, "completion_tokens": 10},
                    attempts=[],
                )
                return JsonCompletionResult(
                    parsed=payload,
                    violations=[],
                    response=resp,
                    retry_used=False,
                )

        self.assertEqual(resolve_tier_subdir_name("a"), "Tier_A")
        self.assertEqual(resolve_tier_subdir_name("B"), "Tier_B")
        self.assertEqual(resolve_tier_subdir_name("C"), "Tier_C")
        self.assertEqual(resolve_tier_subdir_name(None), "Tier_Other")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_path = tmp_dir / "ledger.sqlite"
            backup_path = tmp_dir / "backup.sqlite"
            out_dir = tmp_dir / "out"
            settings_path = tmp_dir / "settings.json"
            facts_path = tmp_dir / "facts.json"

            facts_list = [
                {
                    "id": "FACT-1",
                    "text": "Master Computer Science student with Python FastAPI backend engineering experience.",
                    "confirmed": True,
                    "source": "cv",
                }
            ]
            facts_path.write_text(
                json.dumps({"facts_version": 1, "facts": facts_list}),
                encoding="utf-8",
            )
            settings_obj = {
                "mode": "approval",
                "dailyCostCapUsd": 0,
                "dailyAiPassCap": 0,
                "maxJobsPerRun": 0,
                "timezone": "Europe/Berlin",
                "freshness": {"maxAgeDays": 30, "ingestCooldownMinutes": 180},
                "scoring": {
                    "passageThreshold": 0,
                    "rerankPassageThreshold": 0,
                    "scoringPoolLimit": 0,
                    "topNCandidates": 0,
                },
                "boards": [],
            }
            settings_path.write_text(json.dumps(settings_obj), encoding="utf-8")
            _, rank_fp = build_profile_query(facts_list, settings_obj, facts_version=1)

            now_utc = datetime.now(timezone.utc)
            today_day = now_utc.date().isoformat()
            one_day_ago = (now_utc - timedelta(days=1)).date().isoformat()
            two_days_ago = (now_utc - timedelta(days=2)).date().isoformat()

            # First verify topNCandidates=0 & scoringPoolLimit=0 select ALL candidates when Stage 1 triggers.
            score_db = tmp_dir / "score.sqlite"
            s_conn = connect(db_path=score_db)
            try:
                init_schema(s_conn)
                with s_conn:
                    for idx in range(1, 4):
                        s_conn.execute(
                            """
                            INSERT INTO jobs (apply_url_key, apply_url, title_key, company, title, description, posted_at, posted_day, first_seen_at, origin)
                            VALUES (?, ?, ?, ?, 'Werkstudent Python', 'Python FastAPI Germany', ?, ?, ?, 'arbeitnow')
                            """,
                            (f"su{idx}", f"https://ex.com/s{idx}", f"st{idx}", f"ScoreCo{idx}", today_day, today_day, now_utc.isoformat()),
                        )
                        s_conn.execute(
                            "INSERT INTO rank_state (job_id, first_seen_at) VALUES (?, ?)",
                            (idx, now_utc.isoformat()),
                        )
            finally:
                s_conn.close()
            scored = score_candidates(
                db_path=score_db,
                backup_path=None,
                settings_path=settings_path,
                facts_path=facts_path,
                passage_threshold=0,
                embed_fn=lambda _c, items, _t, _m: [[1.0, 0.0, 0.0, 0.0] for _ in items],
                persist_tiers=False,
            )
            self.assertTrue(scored["stage1_triggered"])
            self.assertEqual(scored["selected_count"], 3)

            # Now test full wave execution with pre-maxed daily_spend + Tiers A, B, C + Tier folders.
            conn = connect(db_path=db_path)
            try:
                init_schema(conn)
                with conn:
                    # Job 1: Tier A, older day
                    conn.execute(
                        """
                        INSERT INTO jobs (apply_url_key, apply_url, title_key, company, title, description, posted_at, posted_day, first_seen_at, origin)
                        VALUES ('w1', 'https://ex.com/w1', 'wt1', 'AlphaGmbH', 'Working Student Python', 'We are hiring working students to support our Python and FastAPI backend engineering services and REST APIs in Germany.', ?, ?, ?, 'arbeitnow')
                        """,
                        (two_days_ago, two_days_ago, now_utc.isoformat()),
                    )
                    # Job 2: Tier B, mid day
                    conn.execute(
                        """
                        INSERT INTO jobs (apply_url_key, apply_url, title_key, company, title, description, posted_at, posted_day, first_seen_at, origin)
                        VALUES ('w2', 'https://ex.com/w2', 'wt2', 'BetaGmbH', 'Working Student Backend', 'We are hiring working students with solid Python programming experience to maintain backend services and automation pipelines.', ?, ?, ?, 'arbeitnow')
                        """,
                        (one_day_ago, one_day_ago, now_utc.isoformat()),
                    )
                    # Job 3: Tier C, newest day (wave ordering should still process A -> B -> C!)
                    conn.execute(
                        """
                        INSERT INTO jobs (apply_url_key, apply_url, title_key, company, title, description, posted_at, posted_day, first_seen_at, origin)
                        VALUES ('w3', 'https://ex.com/w3', 'wt3', 'GammaGmbH', 'Working Student Cloud', 'We are hiring working students with Python experience to assist our remote cloud infrastructure engineering team across Germany.', ?, ?, ?, 'arbeitnow')
                        """,
                        (today_day, today_day, now_utc.isoformat()),
                    )
                    for jid, tier, score in ((1, "A", 1.2), (2, "B", 0.7), (3, "C", 0.2)):
                        conn.execute(
                            """
                            INSERT INTO rank_state (job_id, score, tier, ranked_at, rank_fingerprint, first_seen_at)
                            VALUES (?, ?, ?, ?, ?, ?)
                            """,
                            (jid, score, tier, now_utc.isoformat(), rank_fp, now_utc.isoformat()),
                        )
                    # Seed daily_spend at old cap (25 AI passes & $1.50) to prove 0-caps never block.
                    conn.execute(
                        "INSERT INTO daily_spend (utc_date, ai_passes, spend_usd) VALUES (?, 25, 1.50)",
                        (now_utc.date().isoformat(),),
                    )
            finally:
                conn.close()

            dry = _dry_run_summary(
                effective_mode="approval",
                board_filter=None,
                max_jobs=None,
                db_path=db_path,
                settings=settings_obj,
                facts_path=facts_path,
            )
            self.assertEqual(dry["db_summary"]["tier_ab_pending_eligibility"], 2)
            self.assertEqual(dry["db_summary"]["all_tiers_pending_eligibility"], 3)
            self.assertIsNone(dry["max_jobs"])

            fake_router = _MultiRoleRouter()
            res = run_pipeline(
                mode="approval",
                db_path=db_path,
                backup_path=backup_path,
                out_dir=out_dir,
                settings_path=settings_path,
                facts_path=facts_path,
                models_path=WORKSPACE_ROOT / "config" / "models.yaml",
                template_md_path=WORKSPACE_ROOT / "template" / "cover-letter.template.md",
                template_docx_path=WORKSPACE_ROOT / "template" / "cover_letter_template.docx",
                rules_md_path=WORKSPACE_ROOT / "template" / "cover-letter.rules.md",
                router=fake_router,
            )
            self.assertTrue(res["ok"])
            self.assertFalse(res["resumed_pending_only"])
            self.assertIsNone(res["max_jobs"])
            self.assertEqual(res["stages"]["stage5_eligibility"]["processed_count"], 3)
            self.assertIsNone(res["stages"]["stage5_eligibility"]["stopped_reason"])
            self.assertEqual(res["stages"]["stage6_export"]["exported_count"], 3)
            self.assertEqual(res["stages"]["stage6_export"]["blocked_count"], 0)

            bundles = res["exported_bundles"]
            self.assertEqual([int(b["job_id"]) for b in bundles], [1, 2, 3])
            self.assertEqual([b["tier"] for b in bundles], ["A", "B", "C"])
            self.assertEqual([b["verdict"] for b in bundles], ["ELIGIBLE", "ELIGIBLE", "ELIGIBLE"])
            # Prove wave execution: Tier A analyzer & drafter finish BEFORE Tier B BEFORE Tier C.
            wave_trace = [
                (r, "Alpha" if "AlphaGmbH" in p else ("Beta" if "BetaGmbH" in p else "Gamma"))
                for r, p in fake_router.roles_and_prompts
                if r in ("analyzer", "drafter")
            ]
            self.assertEqual(
                wave_trace,
                [
                    ("analyzer", "Alpha"),
                    ("drafter", "Alpha"),
                    ("analyzer", "Beta"),
                    ("drafter", "Beta"),
                    ("analyzer", "Gamma"),
                    ("drafter", "Gamma"),
                ],
            )

            for expected_tier, bundle in zip(("Tier_A", "Tier_B", "Tier_C"), bundles):
                bdir = Path(bundle["bundle_dir"])
                self.assertEqual(bdir.parent.name, expected_tier)
                self.assertTrue((bdir / "cover_letter.docx").is_file())
                report = json.loads((bdir / "check_report.json").read_text(encoding="utf-8"))
                self.assertEqual(report["tier_folder"], expected_tier)

            # Confirm maintenance cleans stale staging dirs both at top-level out_dir and inside Tier_*.
            stale_root = out_dir / ".old_98_stale"
            stale_nested = out_dir / "Tier_A" / ".tmp_99_stale"
            stale_root.mkdir(parents=True, exist_ok=True)
            stale_nested.mkdir(parents=True, exist_ok=True)
            removed_dirs, _kept_dirs = clean_stale_staging_dirs(out_dir=out_dir, stale_hours=0.0)
            self.assertEqual(set(removed_dirs), {".old_98_stale", "Tier_A/.tmp_99_stale"})
            self.assertTrue((Path(bundles[0]["bundle_dir"]) / "cover_letter.docx").is_file())

            # Fast resume returns pending bundles across all Tier subfolders.
            resumed = run_pipeline(
                mode="approval",
                db_path=db_path,
                backup_path=backup_path,
                out_dir=out_dir,
                settings_path=settings_path,
                facts_path=facts_path,
            )
            self.assertTrue(resumed["resumed_pending_only"])
            self.assertEqual(resumed["pending_resumed_count"], 3)


if __name__ == "__main__":
    unittest.main()
