"""Tests for Google gemini-decision-1 Stage 1 Gate, SmartRecruiters backfill, and Sanity Mode."""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = WORKSPACE_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from common.decisions import FIXED_DECISION_MODEL, GoogleDecisionClient  # noqa: E402
from common.envutil import get_gemini_api_key, get_secret, require_gemini_api_key  # noqa: E402
from common.ledger import connect, init_schema  # noqa: E402
from common.models import (  # noqa: E402
    InvalidModelRequestError,
    ModelPolicyError,
    UpstreamUnavailableError,
)
from common.ratelimit import (  # noqa: E402
    GoogleAuthError,
    GoogleDailyCapReachedError,
    GoogleLimiter,
    GoogleQuotaError,
)
from common.tokens import estimate_tokens  # noqa: E402
from dashboard_stats import collect_dashboard_stats, render_dashboard_html  # noqa: E402
from decision_gate import (  # noqa: E402
    build_decision_questions,
    run_decision_gate_batch,
)
from ingest_jobs import (  # noqa: E402
    KnownJobIndex,
    _reconcile_stage0_filter_changes,
    canonical_apply_url_key,
    canonical_title_key,
    compute_filter_fingerprint,
    run_ingest_cycle,
)
from run_pipeline import _dry_run_summary, run_pipeline_stage  # noqa: E402
from score_jobs import EMBED_ITEM_MAX_TOKENS, prepare_job_chunks, score_candidates  # noqa: E402


def _mock_decision_payload(
    *,
    work_hours: float = 0.96,
    location: float = 0.95,
    language: float = 0.94,
    student_degree: float = 0.93,
    overall: str = "eligible",
    confidence: float = 0.94,
    input_tokens: int = 280,
) -> dict[str, Any]:
    probs = {"eligible": 0.03, "unclear": 0.03, "ineligible": 0.03}
    probs[overall] = 0.94
    return {
        "answers": {
            "work_hours_ok": {"type": "noul", "noul": work_hours, "confidence": confidence},
            "location_ok": {"type": "noul", "noul": location, "confidence": confidence},
            "language_ok": {"type": "noul", "noul": language, "confidence": confidence},
            "student_degree_ok": {"type": "noul", "noul": student_degree, "confidence": confidence},
            "overall_verdict": {
                "type": "choice",
                "choice": overall,
                "probabilities": probs,
                "confidence": confidence,
            },
        },
        "usage": {
            "total_tokens": input_tokens,
            "total_input_tokens": input_tokens,
            "total_output_tokens": 0,
            "input_tokens_by_modality": [{"modality": "text", "tokens": input_tokens}],
        },
    }


class DecisionGateTests(unittest.TestCase):
    """Verify gemini-decision-1 wire contract, zero-fallback rules, Stage 0 backfill, and gating."""

    def test_envutil_supports_exact_and_mixed_case_gemini_key(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text("Gemini_API_KEY=test-gem-secret-123\n", encoding="utf-8")
            with patch.dict(os.environ, {}, clear=True):
                self.assertEqual(get_secret("GEMINI_API_KEY", env_path=env_file), "test-gem-secret-123")
                self.assertEqual(get_gemini_api_key(env_path=env_file), "test-gem-secret-123")
                self.assertEqual(require_gemini_api_key(env_path=env_file), "test-gem-secret-123")

    def test_google_limiter_isolates_daily_cap_and_handles_id2(self) -> None:
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        init_schema(conn)
        try:
            limiter = GoogleLimiter(
                requests_per_minute=6000.0,
                daily_request_cap=2,
                jitter_range=(0.0, 0.0),
                idle_commit_cushion=0.0,
            )
            limiter.acquire(conn, utc_date="2026-11-15")
            GoogleLimiter.record_call(conn, requests_delta=1, input_tokens_delta=300, utc_date="2026-11-15")
            limiter.acquire(conn, utc_date="2026-11-15")
            GoogleLimiter.record_call(conn, requests_delta=1, input_tokens_delta=250, utc_date="2026-11-15")

            with self.assertRaises(GoogleDailyCapReachedError):
                limiter.acquire(conn, utc_date="2026-11-15")

            # Must NOT touch NVIDIA NIM daily_spend!
            nim_spend = conn.execute("SELECT COUNT(*) FROM daily_spend").fetchone()[0]
            self.assertEqual(nim_spend, 0)
            usage = GoogleLimiter.get_daily_usage(conn, utc_date="2026-11-15")
            self.assertEqual(usage["requests"], 2)
            self.assertEqual(usage["input_tokens"], 550)
        finally:
            conn.close()

    def test_google_decision_client_wire_contract_retries_and_no_fallback(self) -> None:
        with self.assertRaises(ModelPolicyError):
            GoogleDecisionClient(model="gemini-2.5-flash")

        seen_bodies: list[dict[str, Any]] = []
        attempts = 0

        def retry_then_ok(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            self.assertEqual(request.headers.get("x-goog-api-key"), "gem-test-key")
            seen_bodies.append(json.loads(request.content.decode("utf-8")))
            if attempts == 1:
                raise httpx.ConnectError("simulated transient DNS")
            if attempts == 2:
                return httpx.Response(503, text="upstream busy", headers={"Retry-After": "0"})
            return httpx.Response(200, json=_mock_decision_payload())

        limiter = GoogleLimiter(
            requests_per_minute=60000.0,
            jitter_range=(0.0, 0.0),
            idle_commit_cushion=0.0,
            max_retry_delay_s=0.02,
        )
        questions = build_decision_questions()
        with GoogleDecisionClient(
            model=FIXED_DECISION_MODEL,
            api_key="gem-test-key",
            limiter=limiter,
            max_retries=3,
            transport=httpx.MockTransport(retry_then_ok),
        ) as client:
            resp = client.evaluate(input_text="Sample job body", questions=questions)

        self.assertEqual(attempts, 3)
        self.assertEqual(seen_bodies[-1]["model"], "gemini-decision-1")
        self.assertIn("instructions", seen_bodies[-1]["questions"]["work_hours_ok"])
        self.assertNotIn("question", seen_bodies[-1]["questions"]["work_hours_ok"])
        self.assertAlmostEqual(resp.answers["work_hours_ok"].noul, 0.96)
        self.assertEqual(resp.total_input_tokens, 280)
        self.assertEqual(resp.total_output_tokens, 0)

        for status, exc_cls in (
            (401, GoogleAuthError),
            (402, GoogleQuotaError),
            (400, InvalidModelRequestError),
            (429, UpstreamUnavailableError),
        ):
            def err_handler(_req: httpx.Request, code: int = status) -> httpx.Response:
                return httpx.Response(code, text=f"error {code}")

            with GoogleDecisionClient(
                model=FIXED_DECISION_MODEL,
                api_key="gem-test-key",
                limiter=limiter,
                max_retries=1,
                transport=httpx.MockTransport(err_handler),
            ) as err_client:
                with self.assertRaises(exc_cls):
                    err_client.evaluate(input_text="Sample", questions=questions)

    def test_smartrecruiters_incomplete_backfill_and_no_empty_stubs(self) -> None:
        now_dt = datetime.now(timezone.utc)
        today_str = now_dt.date().isoformat()
        detail_calls: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            url = str(request.url)
            if url.endswith("/postings/sr-backfill"):
                detail_calls.append(url)
                return httpx.Response(
                    200,
                    json={
                        "applyUrl": "https://jobs.smartrecruiters.com/BoschGroup/sr-backfill",
                        "jobAd": {
                            "sections": {
                                "jobDescription": {
                                    "text": (
                                        "<p>Werkstudent Software & AI (m/w/d) in Berlin, "
                                        "flexible 20h/Woche, Deutsch B2 ausreichend, Python und Linux.</p>" * 2
                                    )
                                }
                            }
                        },
                    },
                )
            if "/companies/BoschGroup/postings?" in url:
                return httpx.Response(
                    200,
                    json={
                        "totalFound": 2,
                        "limit": 100,
                        "offset": 0,
                        "content": [
                            {
                                "id": "sr-backfill",
                                "name": "Werkstudent Software & AI (m/w/d)",
                                "location": {"city": "Berlin", "country": "de", "remote": False},
                                "typeOfEmployment": {"label": "Part-time"},
                                "releasedDate": f"{today_str}T09:00:00.000Z",
                                "ref": "https://api.smartrecruiters.com/v1/companies/BoschGroup/postings/sr-backfill",
                            },
                            {
                                "id": "sr-skip-stuttgart",
                                "name": "Senior Principal VP Architect",
                                "location": {"city": "Stuttgart", "country": "de", "remote": False},
                                "typeOfEmployment": {"label": "Full-time"},
                                "releasedDate": f"{today_str}T09:00:00.000Z",
                                "ref": "https://api.smartrecruiters.com/v1/companies/BoschGroup/postings/sr-skip-stuttgart",
                            },
                        ],
                    },
                )
            return httpx.Response(404, text="not found")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_path = tmp_dir / "sr.sqlite"
            backup_path = tmp_dir / "sr_backup.sqlite"
            settings_path = tmp_dir / "settings.json"
            settings_obj = json.loads((WORKSPACE_ROOT / "config" / "settings.json").read_text(encoding="utf-8"))
            settings_obj["atsDiscovery"]["enabled"] = False
            settings_obj["boards"] = [
                {
                    "id": "smartrecruiters-bosch-de",
                    "type": "smartrecruiters",
                    "company": "Bosch Group",
                    "url": "https://api.smartrecruiters.com/v1/companies/BoschGroup/postings?country=de&limit=100",
                    "detailBaseUrl": "https://api.smartrecruiters.com/v1/companies/BoschGroup/postings/",
                    "maxDetails": 50,
                    "enabled": True,
                }
            ]
            settings_path.write_text(json.dumps(settings_obj), encoding="utf-8")

            # Seed an existing incomplete Bosch stub (< 120 chars) like the old production bug.
            conn = connect(db_path=db_path)
            try:
                init_schema(conn)
                with conn:
                    conn.execute(
                        """
                        INSERT INTO jobs (
                            apply_url_key, apply_url, title_key, company, title,
                            description, skills, posted_at, posted_day, first_seen_at, origin
                        ) VALUES (?, ?, ?, ?, ?, ?, '', ?, ?, ?, 'smartrecruiters')
                        """,
                        (
                            canonical_apply_url_key("https://jobs.smartrecruiters.com/BoschGroup/sr-backfill"),
                            "https://jobs.smartrecruiters.com/BoschGroup/sr-backfill",
                            canonical_title_key("Bosch Group", "Werkstudent Software & AI (m/w/d)"),
                            "Bosch Group",
                            "Werkstudent Software & AI (m/w/d)",
                            "Location: Berlin, DE Employment: Part-time",
                            f"{today_str}T09:00:00Z",
                            today_str,
                            now_dt.isoformat(),
                        ),
                    )
                    jid = int(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
                    conn.execute(
                        """
                        INSERT INTO job_listings (
                            job_id, source_id, external_id, listing_url, first_seen_at, last_seen_at
                        ) VALUES (?, 'smartrecruiters-bosch-de', 'sr-backfill', 'https://ex.com', ?, ?)
                        """,
                        (jid, now_dt.isoformat(), now_dt.isoformat()),
                    )
                    conn.execute(
                        """
                        INSERT INTO eligibility (job_id, verdict, quote, fingerprint, updated_at)
                        VALUES (?, 'INELIGIBLE', 'excluded_language', 'stage0:legacy', ?)
                        """,
                        (jid, now_dt.isoformat()),
                    )
                idx = KnownJobIndex(conn)
                self.assertFalse(
                    idx.is_known(
                        source_id="smartrecruiters-bosch-de",
                        external_id="sr-backfill",
                        skip_if_incomplete=True,
                    )
                )
            finally:
                conn.close()

            run_ingest_cycle(
                db_path=db_path,
                backup_path=backup_path,
                settings_path=settings_path,
                force_ingest=True,
                transport=httpx.MockTransport(handler),
                limiter_kwargs={"min_delay_s": 0.0, "max_delay_s": 0.0, "host_min_delays": {}},
            )
            self.assertEqual(len(detail_calls), 1)

            conn = connect(db_path=db_path)
            try:
                rows = conn.execute("SELECT id, title, description FROM jobs").fetchall()
                # Senior Stuttgart listing without detail fetch MUST NOT create an empty stub row.
                self.assertEqual(len(rows), 1)
                self.assertGreater(len(rows[0]["description"]), 150)
                # Sanity-mode Stage 0 reconciliation MUST restore the legacy regex exclusion row!
                self.assertIsNone(
                    conn.execute("SELECT 1 FROM eligibility WHERE job_id = ?", (rows[0]["id"],)).fetchone()
                )
            finally:
                conn.close()

    def test_decision_gate_screens_before_scoring_and_surfaces_in_dashboard(self) -> None:
        now_dt = datetime.now(timezone.utc)
        today_str = now_dt.date().isoformat()
        dg_requests: list[str] = []

        def dg_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            txt = body["input"]
            dg_requests.append(txt)
            if "Senior Director" in txt:
                return httpx.Response(
                    200,
                    json=_mock_decision_payload(
                        work_hours=0.04,
                        language=0.05,
                        location=0.04,
                        student_degree=0.06,
                        overall="ineligible",
                        confidence=0.96,
                    ),
                )
            return httpx.Response(
                200,
                json=_mock_decision_payload(
                    work_hours=0.95,
                    language=0.92,
                    location=0.97,
                    student_degree=0.91,
                    overall="eligible",
                    confidence=0.93,
                ),
            )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_path = tmp_dir / "gate.sqlite"
            backup_path = tmp_dir / "gate_backup.sqlite"
            out_dir = tmp_dir / "out"
            settings_path = tmp_dir / "settings.json"
            facts_path = tmp_dir / "facts.json"

            facts_list = [
                {
                    "id": "FACT-1",
                    "text": "B.Sc. Informatik Student (Example University), Python, Linux, KI-Systeme, Werkstudent 20h.",
                    "confirmed": True,
                    "source": "cv",
                }
            ]
            facts_path.write_text(json.dumps({"facts_version": 1, "facts": facts_list}), encoding="utf-8")
            settings_obj = json.loads((WORKSPACE_ROOT / "config" / "settings.json").read_text(encoding="utf-8"))
            settings_obj["decisionGate"]["requestsPerMinute"] = 60000
            settings_obj["decisionGate"]["maxRetries"] = 1
            settings_obj["scoring"]["passageThreshold"] = 1
            settings_obj["scoring"]["topNCandidates"] = 10
            settings_path.write_text(json.dumps(settings_obj), encoding="utf-8")

            conn = connect(db_path=db_path)
            try:
                init_schema(conn)
                subtle_good_desc = (
                    "Werkstudent Software & AI (m/w/d), 100% Remote Deutschland, "
                    "B2 Deutsch ausreichend (Englisch C1 von Vorteil). Einmal im Jahr Team-Event."
                ) * 2
                bad_senior_desc = (
                    "Unbefristete Vollzeit 40h/Woche in München Präsenz. "
                    "Abgeschlossenes Informatik-Studium und Deutsch C2 zwingend."
                ) * 2
                with conn:
                    for jid, company, title, desc in (
                        (1, "GoodAI GmbH", "Werkstudent Python & AI", subtle_good_desc),
                        (2, "LegacyExec AG", "Senior Director Architecture", bad_senior_desc),
                        (3, "StubCo", "Short Stub", "Location: Remote"),
                    ):
                        conn.execute(
                            """
                            INSERT INTO jobs (
                                id, apply_url_key, apply_url, title_key, company, title,
                                description, skills, posted_at, posted_day, first_seen_at, origin
                            ) VALUES (?, ?, ?, ?, ?, ?, ?, '', ?, ?, ?, 'arbeitnow')
                            """,
                            (
                                jid,
                                f"https://ex.com/{jid}",
                                f"https://ex.com/{jid}",
                                f"{company.lower()}::{title.lower()}",
                                company,
                                title,
                                desc,
                                f"{today_str}T08:00:00Z",
                                today_str,
                                now_dt.isoformat(),
                            ),
                        )
                    # Job 4: Already audited by Stage 5 (64-hex fingerprint) -> MUST NOT be overwritten!
                    conn.execute(
                        """
                        INSERT INTO jobs (
                            id, apply_url_key, apply_url, title_key, company, title,
                            description, skills, posted_at, posted_day, first_seen_at, origin
                        ) VALUES (4, 'https://ex.com/4', 'https://ex.com/4', 'stage5co::werkstudent', 'Stage5Co',
                                  'Werkstudent Verified', ?, '', ?, ?, ?, 'arbeitnow')
                        """,
                        (subtle_good_desc, f"{today_str}T08:00:00Z", today_str, now_dt.isoformat()),
                    )
                    conn.execute(
                        """
                        INSERT INTO eligibility (job_id, verdict, quote, fingerprint, updated_at)
                        VALUES (4, 'ELIGIBLE', 'Stage 5 [FACT-1]', ?, ?)
                        """,
                        ("a" * 64, now_dt.isoformat()),
                    )
            finally:
                conn.close()

            limiter = GoogleLimiter(
                requests_per_minute=60000.0,
                jitter_range=(0.0, 0.0),
                idle_commit_cushion=0.0,
            )
            dg_summary = run_decision_gate_batch(
                db_path=db_path,
                backup_path=backup_path,
                settings_path=settings_path,
                concurrency=2,
                transport=httpx.MockTransport(dg_handler),
                api_key="gem-test-key",
                limiter=limiter,
            )
            self.assertEqual(dg_summary["eligible"], 1)
            self.assertEqual(dg_summary["ineligible"], 1)
            self.assertEqual(dg_summary["stub_unclear"], 1)
            self.assertEqual(dg_summary["cache_hits"], 1)  # Job 4 Stage 5 64-hex audit preserved!
            # Only the 2 substantive postings hit the Decisions API (short stub did not waste a call).
            self.assertEqual(len(dg_requests), 2)

            # Second run hits 100% cache -> 0 new API calls!
            dg_cached = run_decision_gate_batch(
                db_path=db_path,
                backup_path=None,
                settings_path=settings_path,
                transport=httpx.MockTransport(dg_handler),
                api_key="gem-test-key",
                limiter=limiter,
            )
            self.assertEqual(dg_cached["cache_hits"], 4)
            self.assertEqual(len(dg_requests), 2)

            # Stage 2 scoring sees ONLY non-INELIGIBLE jobs (1 + 3, NEVER Senior Director 2!).
            embedded_titles: list[str] = []

            def fake_embed(_conn: sqlite3.Connection, items: list[str], input_type: str, _model: str) -> list[list[float]]:
                if input_type == "passage":
                    embedded_titles.extend(items)
                return [[0.4, 0.4, 0.4, 0.4] for _ in items]

            scored = score_candidates(
                db_path=db_path,
                backup_path=None,
                settings_path=settings_path,
                facts_path=facts_path,
                embed_fn=fake_embed,
                persist_tiers=True,
            )
            selected_ids = {int(c["job_id"]) for c in scored["selected"]}
            self.assertIn(1, selected_ids)
            self.assertNotIn(2, selected_ids)
            self.assertFalse(any("Senior Director" in t for t in embedded_titles))

            # Verify dashboard stats & HTML surface Decision Gate counts and English-only rendering.
            dash = collect_dashboard_stats(
                db_path=db_path,
                settings_path=settings_path,
                out_dir=out_dir,
            )
            self.assertEqual(dash["overview"]["decision_gate"]["evaluated_total"], 3)
            self.assertEqual(dash["overview"]["decision_gate"]["ineligible"], 1)
            self.assertEqual(dash["overview"]["decision_gate"]["today_requests"], 2)
            rej_stages = {r["job_id"]: r["stage"] for r in dash["rejected_jobs"]}
            self.assertEqual(rej_stages.get(2), "decision")
            html_out = render_dashboard_html(dash)
            self.assertIn("Decision Gate", html_out)
            self.assertNotRegex(html_out, r"[\u0600-\u06FF]")

            # Dry run exposes Gemini configuration readiness cleanly.
            with patch.dict(os.environ, {"Gemini_API_KEY": "gem-test-key", "NVIDIA_API_KEY": "nv-test"}):
                dry = _dry_run_summary(
                    effective_mode="approval",
                    board_filter=None,
                    max_jobs=None,
                    db_path=db_path,
                    settings=settings_obj,
                    facts_path=facts_path,
                )
            self.assertTrue(dry["decision_gate_enabled"])
            self.assertTrue(dry["gemini_api_key_configured"])

    def test_score_jobs_caps_chunks_strictly_below_embed_limit(self) -> None:
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        init_schema(conn)
        try:
            huge_desc = "Python FastAPI Machine Learning Linux Backend Development " * 600
            conn.execute(
                """
                INSERT INTO jobs (
                    id, apply_url_key, apply_url, title_key, company, title, description, first_seen_at, origin
                ) VALUES (1, 'k1', 'https://ex.com/1', 'tk1', 'MegaCo', 'Werkstudent', ?, ?, 'arbeitnow')
                """,
                (huge_desc, datetime.now(timezone.utc).isoformat()),
            )
            row = conn.execute(
                "SELECT id, company, title, description, skills FROM jobs WHERE id = 1"
            ).fetchone()
            chunks = prepare_job_chunks(
                conn,
                [row],
                max_chunk_tokens=EMBED_ITEM_MAX_TOKENS - 128,
            )
            self.assertGreater(len(chunks[1]), 1)
            for c in chunks[1]:
                self.assertLessEqual(estimate_tokens(c), EMBED_ITEM_MAX_TOKENS)
        finally:
            conn.close()

    def test_run_pipeline_score_stage_executes_decision_gate_first(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_path = tmp_dir / "pipe.sqlite"
            backup_path = tmp_dir / "pipe_backup.sqlite"
            out_dir = tmp_dir / "out"
            settings_path = tmp_dir / "settings.json"
            facts_path = tmp_dir / "facts.json"

            facts_path.write_text(
                json.dumps({"facts_version": 1, "facts": [{"id": "F1", "text": "Python student", "confirmed": True}]}),
                encoding="utf-8",
            )
            settings_obj = json.loads((WORKSPACE_ROOT / "config" / "settings.json").read_text(encoding="utf-8"))
            settings_path.write_text(json.dumps(settings_obj), encoding="utf-8")

            call_order: list[str] = []

            def fake_ingest(**_kw: Any) -> dict[str, Any]:
                return {"stats": {"processed": 0, "inserted_or_updated": 0}}

            def fake_dg(**_kw: Any) -> dict[str, Any]:
                call_order.append("decision_gate")
                return {"evaluated": 2, "eligible": 1, "ineligible": 1, "unclear": 0}

            def fake_score(**_kw: Any) -> dict[str, Any]:
                call_order.append("score_candidates")
                return {"candidate_jobs": 1, "total_passages": 1, "stage1_triggered": False, "selected_count": 1, "overflow_count": 0, "selected": []}

            with (
                patch("ingest_jobs.run_ingest_cycle", side_effect=fake_ingest),
                patch("decision_gate.run_decision_gate_batch", side_effect=fake_dg),
                patch("score_jobs.score_candidates", side_effect=fake_score),
            ):
                r_ing = run_pipeline_stage(
                    stage="ingest",
                    db_path=db_path,
                    backup_path=backup_path,
                    out_dir=out_dir,
                    settings_path=settings_path,
                    facts_path=facts_path,
                )
                run_pipeline_stage(
                    stage="score",
                    run_id=int(r_ing["run_id"]),
                    db_path=db_path,
                    backup_path=backup_path,
                    out_dir=out_dir,
                    settings_path=settings_path,
                    facts_path=facts_path,
                )
            self.assertEqual(call_order, ["decision_gate", "score_candidates"])


class _NoopNimLimiter:
    """No-op NVIDIA NIM limiter double for isolated embedding/rerank unit tests."""

    def acquire(self, conn: sqlite3.Connection, family: str = "retrieval") -> float:
        return 0.0

    def record_call(self, conn: sqlite3.Connection, family: str = "retrieval") -> None:
        return None

    def backoff_delay(self, attempt: int) -> float:
        return 0.0


class NvidiaSafetyFallbackTests(unittest.TestCase):
    """Tests for HTTP 422 content-safety batch isolation and prefix recovery."""

    def test_embeddings_422_bisects_recovers_prefix_and_falls_back_zero_vector(self) -> None:
        import score_jobs

        clean_a = "Python backend student developer"
        long_tail = (
            ("Working Student Applied AI Software Engineering " * 30).strip()
            + " __TRIGGER_TAIL__"
        )
        clean_b = "Data Engineering intern"
        permanent = "ALWAYS_BLOCKED_SAFETY_TEXT"

        def handler(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content.decode("utf-8"))
            inputs: list[str] = payload["input"]
            for text in inputs:
                if "__TRIGGER_TAIL__" in text or permanent in text:
                    return httpx.Response(
                        422,
                        json={"error": {"message": "input rejected by content safety screening"}},
                    )
            vectors: list[list[float]] = []
            for text in inputs:
                if text == clean_a:
                    vectors.append([0.5, 0.5, 0.0, 0.0])
                elif text.startswith("Working Student Applied AI"):
                    vectors.append([0.9, 0.1, 0.0, 0.0])
                elif text == clean_b:
                    vectors.append([0.1, 0.9, 0.0, 0.0])
                else:
                    vectors.append([0.2, 0.2, 0.2, 0.4])
            return httpx.Response(
                200,
                json={"data": [{"index": i, "embedding": vec} for i, vec in enumerate(vectors)]},
            )

        conn = sqlite3.connect(":memory:")
        try:
            with patch.dict(os.environ, {"NVIDIA_API_KEY": "nvapi-unit-test"}):
                vecs = score_jobs.call_nvidia_embeddings(
                    conn,
                    [clean_a, long_tail, clean_b, permanent],
                    input_type="passage",
                    batch_size=4,
                    embed_dimensions=4,
                    limiter=_NoopNimLimiter(),
                    transport=httpx.MockTransport(handler),
                )
        finally:
            conn.close()

        self.assertEqual(
            vecs,
            [
                [0.5, 0.5, 0.0, 0.0],
                [0.9, 0.1, 0.0, 0.0],
                [0.1, 0.9, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ],
        )

    def test_embeddings_non_safety_422_raises_runtime_error_without_fallback(self) -> None:
        import score_jobs

        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(422, json={"error": {"message": "malformed payload field"}})

        conn = sqlite3.connect(":memory:")
        try:
            with patch.dict(os.environ, {"NVIDIA_API_KEY": "nvapi-unit-test"}):
                with self.assertRaises(RuntimeError):
                    score_jobs.call_nvidia_embeddings(
                        conn,
                        ["invalid payload " * 100],
                        input_type="passage",
                        embed_dimensions=4,
                        limiter=_NoopNimLimiter(),
                        transport=httpx.MockTransport(handler),
                    )
        finally:
            conn.close()

        self.assertEqual(calls, 1)

    def test_rerank_422_safety_recovers_prefix_and_keeps_valid_job_chunks(self) -> None:
        import rerank_jobs

        long_head_clean = ("Applied AI Werkstudent " * 65).strip()
        long_poisoned = long_head_clean + " __TRIGGER_TAIL__"
        batch_items = [
            (4245, 0, long_poisoned),
            (4246, 0, "Clean backend chunk"),
            (4247, 0, "Clean chunk for multi-chunk job"),
            (4247, 1, ("Second poisoned chunk " * 70).strip() + " __ALWAYS_SAFETY__"),
        ]

        def fake_post(
            conn: sqlite3.Connection,
            client: Any,
            headers: dict[str, str],
            *,
            query_text: str,
            passage_texts: list[str],
            model: str,
            endpoint: str,
            limiter: Any,
        ) -> dict[str, Any]:
            for txt in passage_texts:
                if "__TRIGGER_TAIL__" in txt or "__ALWAYS_SAFETY__" in txt or "Second poisoned" in txt:
                    raise rerank_jobs.InvalidRerankRequestError(
                        422,
                        '{"error": {"message": "input rejected by content safety screening"}}',
                    )
            logits: list[float] = []
            for txt in passage_texts:
                if txt.startswith("Applied AI Werkstudent"):
                    logits.append(0.85)
                elif "multi-chunk" in txt:
                    logits.append(0.7)
                else:
                    logits.append(0.4)
            return {"prompt_tokens": 40 * len(passage_texts), "logits": logits}

        conn = sqlite3.connect(":memory:")
        try:
            marked_failed: list[tuple[list[int], str]] = []
            stats = {"error_422_events": 0, "request_metrics": [], "failed_jobs": []}
            with (
                patch.object(rerank_jobs, "post_rerank_request", side_effect=fake_post),
                patch.object(
                    rerank_jobs,
                    "_mark_jobs_failed",
                    side_effect=lambda c, jids, err: marked_failed.append((list(jids), err)),
                ),
            ):
                job_logits, failed_jobs, _ = rerank_jobs._process_packed_batch(
                    conn,
                    None,
                    {},
                    batch_items,
                    query_text="Applied AI Working Student",
                    job_full_texts={},
                    chunks_by_job={},
                    split_rounds={},
                    active_cpt=3.2,
                    model="mock-rerank",
                    endpoint="https://example.invalid/rerank",
                    limiter=_NoopNimLimiter(),
                    pack_limit=400,
                    stats=stats,
                )

            self.assertEqual(dict(job_logits), {4245: [0.85], 4246: [0.4], 4247: [0.7]})
            self.assertEqual(failed_jobs, set())
            self.assertEqual(marked_failed, [])

            # Non-safety HTTP 422 should still mark the job as failed cleanly.
            bad_stats = {"error_422_events": 0, "request_metrics": [], "failed_jobs": []}
            with (
                patch.object(
                    rerank_jobs,
                    "post_rerank_request",
                    side_effect=rerank_jobs.InvalidRerankRequestError(422, "schema mismatch"),
                ),
                patch.object(
                    rerank_jobs,
                    "_mark_jobs_failed",
                    side_effect=lambda c, jids, err: marked_failed.append((list(jids), err)),
                ),
            ):
                logits_bad, failed_bad, _ = rerank_jobs._process_packed_batch(
                    conn,
                    None,
                    {},
                    [(4248, 0, ("Schema error job " * 90).strip())],
                    query_text="Applied AI Working Student",
                    job_full_texts={},
                    chunks_by_job={},
                    split_rounds={},
                    active_cpt=3.2,
                    model="mock-rerank",
                    endpoint="https://example.invalid/rerank",
                    limiter=_NoopNimLimiter(),
                    pack_limit=400,
                    stats=bad_stats,
                )
            self.assertEqual(dict(logits_bad), {})
            self.assertEqual(failed_bad, {4248})
            self.assertEqual(len(marked_failed), 1)
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()
