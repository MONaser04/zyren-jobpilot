"""Unit tests for read-only dashboard statistics collection and RTL HTML rendering."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = WORKSPACE_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from common.ledger import connect, init_schema
from dashboard_stats import (
    build_n8n_compact_summary,
    collect_dashboard_stats,
    main as dashboard_main,
    render_dashboard_html,
    resolve_mode_profile,
    update_pipeline_mode,
)


class DashboardStatsTest(unittest.TestCase):
    def test_missing_db_returns_zeroed_stats_and_renders_html(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings_path = root / "settings.json"
            settings_path.write_text(
                json.dumps(
                    {
                        "mode": "approval",
                        "dailyCostCapUsd": 0,
                        "dailyAiPassCap": 0,
                        "maxJobsPerRun": 0,
                        "scoring": {"scoringPoolLimit": 0, "topNCandidates": 0},
                        "boards": [{"id": "arbeitnow-de", "type": "arbeitnow"}],
                    }
                ),
                encoding="utf-8",
            )
            stats = collect_dashboard_stats(
                db_path=root / "nonexistent.sqlite",
                settings_path=settings_path,
                out_dir=root / "out",
            )
            self.assertEqual(stats["overview"]["total_jobs"], 0)
            self.assertEqual(stats["overview"]["pending_ai_total"], 0)
            self.assertEqual(stats["sources"][0]["source_id"], "arbeitnow-de")
            self.assertEqual(stats["sources"][0]["total_listings"], 0)

            rendered = render_dashboard_html(stats)
            self.assertIn('lang="en" dir="ltr"', rendered)
            self.assertIn("arbeitnow-de", rendered)
            self.assertIn("Uncapped (Full Market)", rendered)
            self.assertNotRegex(rendered, r"[\u0600-\u06FF]")

    def test_populated_db_aggregates_sources_tiers_outputs_and_escapes_html(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "jobs_ledger.sqlite"
            settings_path = root / "settings.json"
            out_dir = root / "out"
            (out_dir / "Tier_A" / "2026-11-14_acme_1").mkdir(parents=True)
            (out_dir / "Tier_B" / "2026-11-14_beta_2").mkdir(parents=True)
            (out_dir / "Tier_B" / ".hidden").mkdir(parents=True)

            settings_path.write_text(
                json.dumps(
                    {
                        "mode": "approval",
                        "dailyCostCapUsd": 0,
                        "dailyAiPassCap": 0,
                        "maxJobsPerRun": 0,
                        "scoring": {"scoringPoolLimit": 0, "topNCandidates": 0},
                        "freshness": {"maxAgeDays": 30, "timezone": "Europe/Berlin"},
                        "boards": [
                            {"id": "arbeitnow-de", "type": "arbeitnow"},
                            {"id": "empty-board", "type": "greenhouse"},
                        ],
                    }
                ),
                encoding="utf-8",
            )

            now_utc = datetime.now(timezone.utc)
            today_str = now_utc.strftime("%Y-%m-%d")
            now_iso = now_utc.replace(microsecond=0).isoformat()

            conn = connect(db_path)
            init_schema(conn)
            try:
                jobs_data = [
                    # job 1: Tier A, AI ELIGIBLE, approved letter, XSS company test + German title preserved
                    (1, "arbeitnow", "https://example.com/1", "Acme <script>alert(1)</script>", "Werkstudent Softwareentwicklung (m/w/d) – München", today_str, None),
                    # job 2: Tier B, pending AI
                    (2, "greenhouse", "https://example.com/2", "Beta GmbH", "Python Werkstudent", today_str, None),
                    # job 3: Tier C, AI INELIGIBLE
                    (3, "arbeitnow", "https://example.com/3", "Gamma AG", "Java Dev", today_str, None),
                    # job 4: Stage 0 deterministic reject
                    (4, "arbeitnow", "https://example.com/4", "Delta Inc", "Senior Principal Architect", today_str, None),
                    # job 5: Closed Tier A pending AI -> must NOT count in pending_ai_total
                    (5, "greenhouse", "https://example.com/5", "Epsilon", "Go Dev", today_str, now_iso),
                    # job 6: Tier A, AI UNCLEAR, stage6 pending export
                    (6, "ashby", "https://example.com/6", "Zeta AI", "ML Working Student", today_str, None),
                ]
                for jid, origin, url, comp, title, pday, closed_at in jobs_data:
                    conn.execute(
                        """
                        INSERT INTO jobs (id, apply_url_key, apply_url, title_key, company, title,
                                          description, posted_day, first_seen_at, closed_at, origin)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (jid, f"key-{jid}", url, f"tkey-{jid}", comp, title, "desc", pday, now_iso, closed_at, origin),
                    )

                listings = [
                    ("arbeitnow-de", 1),
                    ("arbeitnow-de", 3),
                    ("arbeitnow-de", 4),
                    ("cdx-gh-beta", 2),
                    ("cdx-gh-beta", 5),
                    ("cdx-ashby-zeta", 6),
                ]
                for sid, jid in listings:
                    conn.execute(
                        """
                        INSERT INTO job_listings (job_id, source_id, external_id, listing_url, first_seen_at, last_seen_at)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (jid, sid, f"ext-{jid}", f"https://example.com/{jid}", now_iso, now_iso),
                    )

                ranks = [
                    (1, 0.9, "A"),
                    (2, 0.7, "B"),
                    (3, 0.5, "C"),
                    (5, 0.85, "A"),
                    (6, 0.88, "A"),
                ]
                for jid, score, tier in ranks:
                    conn.execute(
                        """
                        INSERT INTO rank_state (job_id, rank_fingerprint, score, tier, chunk_count, ranked_at, first_seen_at)
                        VALUES (?, ?, ?, ?, 1, ?, ?)
                        """,
                        (jid, f"rfp-{jid}", score, tier, now_iso, now_iso),
                    )

                elig = [
                    (1, "ELIGIBLE", "ai:1"),
                    (3, "INELIGIBLE", "ai:3"),
                    (4, "INELIGIBLE", "stage0:title_senior"),
                    (6, "UNCLEAR", "ai:6"),
                ]
                for jid, verdict, fp in elig:
                    conn.execute(
                        """
                        INSERT INTO eligibility (job_id, verdict, requirements_json, fingerprint, chunk_count, updated_at)
                        VALUES (?, ?, '[]', ?, 1, ?)
                        """,
                        (jid, verdict, fp, now_iso),
                    )

                conn.execute(
                    """
                    INSERT INTO outputs (job_id, kind, status, included, path, created_at, reviewed_at, approved_at)
                    VALUES (1, 'letter', 'approved', 1, ?, ?, ?, ?)
                    """,
                    (str(out_dir / "Tier_A" / "2026-11-14_acme_1" / "cover_letter.docx"), now_iso, now_iso, now_iso),
                )
                conn.execute(
                    """
                    INSERT INTO outputs (job_id, kind, status, included, path, created_at)
                    VALUES (3, 'letter', 'blocked', 0, '', ?)
                    """,
                    (now_iso,),
                )
                conn.execute(
                    """
                    INSERT INTO daily_spend (utc_date, spend_usd, llm_calls, retrieval_calls, ai_passes)
                    VALUES (?, 0.0125, 4, 2, 3)
                    """,
                    (today_str,),
                )
                conn.execute(
                    "INSERT INTO source_state (source_id, discovered_at, payload_json) VALUES (?, ?, ?)",
                    ("board:arbeitnow-de", now_iso, json.dumps({"processed": 3, "prefilter_passed": 2})),
                )
                conn.execute(
                    "INSERT INTO runs (started_at, ended_at, mode, result) VALUES (?, ?, 'approval', ?)",
                    (now_iso, now_iso, json.dumps({"stage0_ingest": {"processed": 6, "boards_executed": 2, "boards_skipped_cooldown": 0}})),
                )
                conn.execute(
                    "INSERT INTO runs (started_at, ended_at, mode) VALUES (?, NULL, 'approval')",
                    (now_iso,),
                )
                conn.commit()
            finally:
                conn.close()

            stats = collect_dashboard_stats(
                db_path=db_path,
                settings_path=settings_path,
                out_dir=out_dir,
            )

            ov = stats["overview"]
            self.assertEqual(ov["total_jobs"], 6)
            self.assertEqual(ov["open_jobs"], 5)
            self.assertEqual(ov["closed_or_expired"], 1)
            self.assertEqual(ov["prefilter_rejected"], 1)
            self.assertEqual(ov["prefilter_passed"], 5)
            self.assertEqual(ov["ranked_total"], 5)
            self.assertEqual(ov["tiers_total"], {"A": 3, "B": 1, "C": 1, "other": 0})
            self.assertEqual(ov["ai_evaluated_total"], 3)
            self.assertEqual(ov["ai_eligible"], 1)
            self.assertEqual(ov["ai_ineligible"], 1)
            self.assertEqual(ov["ai_unclear"], 1)
            self.assertEqual(ov["pending_ai_total"], 1)
            self.assertEqual(ov["pending_ai_by_tier"], {"A": 0, "B": 1, "C": 0})
            self.assertEqual(ov["outputs"]["approved"], 1)
            self.assertEqual(ov["outputs"]["blocked"], 1)
            self.assertEqual(ov["stage6_pending_export"], 1)
            self.assertEqual(ov["today_spend"]["ai_passes"], 3)
            self.assertAlmostEqual(ov["today_spend"]["spend_usd"], 0.0125)
            self.assertEqual(stats["tier_folders_on_disk"]["Tier_A"], 1)
            self.assertEqual(stats["tier_folders_on_disk"]["Tier_B"], 1)
            self.assertIsNotNone(stats["active_run"])

            by_source = {s["source_id"]: s for s in stats["sources"]}
            self.assertEqual(by_source["arbeitnow-de"]["total_listings"], 3)
            self.assertEqual(by_source["arbeitnow-de"]["approved_count"], 1)
            self.assertEqual(by_source["empty-board"]["total_listings"], 0)
            self.assertEqual(by_source["cdx-ashby-zeta"]["board_type"], "cdx_discovered")

            compact = build_n8n_compact_summary(stats)
            self.assertEqual(compact["dashboard_url"], "http://localhost:5678/webhook/jobpilot-dashboard")
            self.assertEqual(compact["pending_ai"]["total"], 1)
            source_ids_in_top = {item["source"] for item in compact["top_sources"]}
            self.assertNotIn("empty-board", source_ids_in_top)
            self.assertIn("arbeitnow-de", source_ids_in_top)

            html_doc = render_dashboard_html(stats)
            self.assertNotIn("<script>alert(1)</script>", html_doc)
            self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", html_doc)
            self.assertIn("Werkstudent Softwareentwicklung (m/w/d) – München", html_doc)
            self.assertIn("$0.0125", html_doc)
            self.assertIn("cdx-ashby-zeta", html_doc)
            self.assertNotRegex(html_doc, r"[\u0600-\u06FF]")

    def test_mode_profile_update_and_1click_ui_controls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings_path = root / "settings.json"
            db_path = root / "ledger.sqlite"
            out_dir = root / "out"
            settings_path.write_text(
                json.dumps(
                    {
                        "mode": "approval",
                        "approval": {"pauseForGmail": True},
                        "dailyCostCapUsd": 0,
                        "dailyAiPassCap": 0,
                        "maxJobsPerRun": 0,
                        "scoring": {"scoringPoolLimit": 0, "topNCandidates": 0},
                        "boards": [],
                    }
                ),
                encoding="utf-8",
            )

            self.assertEqual(resolve_mode_profile(json.loads(settings_path.read_text(encoding="utf-8"))), ("approval", True, "approval"))

            res_smart = update_pipeline_mode("auto_smart", settings_path=settings_path)
            self.assertEqual(res_smart, {"mode": "auto", "pauseForGmail": True, "modeProfile": "auto_smart"})
            saved_smart = json.loads(settings_path.read_text(encoding="utf-8"))
            self.assertEqual(saved_smart["mode"], "auto")
            self.assertTrue(saved_smart["approval"]["pauseForGmail"])

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = dashboard_main(
                    [
                        "--db-path",
                        str(db_path),
                        "--settings-path",
                        str(settings_path),
                        "--out-dir",
                        str(out_dir),
                        "--set-mode",
                        "auto_full",
                        "--format",
                        "json",
                    ]
                )
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            caps = payload["overview"]["caps_config"]
            self.assertEqual(caps["mode"], "auto")
            self.assertFalse(caps["pauseForGmail"])
            self.assertEqual(caps["modeProfile"], "auto_full")

            compact = build_n8n_compact_summary(payload)
            self.assertEqual(compact["mode"], "auto")
            self.assertFalse(compact["pause_for_gmail"])
            self.assertEqual(compact["mode_profile"], "auto_full")

            rendered = render_dashboard_html(payload)
            self.assertIn("setPipelineMode('approval')", rendered)
            self.assertIn("setPipelineMode('auto_smart')", rendered)
            self.assertIn("setPipelineMode('auto_full')", rendered)
            self.assertIn('class="mode-btn active" data-mode="auto_full"', rendered)
            self.assertIn('id="dashboardContent"', rendered)
            self.assertIn("refreshDashboard(); return false;", rendered)
            self.assertIn("safeStorageGet(", rendered)
            self.assertIn("credentials: 'omit'", rendered)
            self.assertNotIn("const saved = sessionStorage.getItem", rendered)
            self.assertNotRegex(rendered, r"[\u0600-\u06FF]")

            update_pipeline_mode("approval", settings_path=settings_path)
            saved_back = json.loads(settings_path.read_text(encoding="utf-8"))
            self.assertEqual(saved_back["mode"], "approval")
            self.assertTrue(saved_back["approval"]["pauseForGmail"])

            with self.assertRaises(ValueError):
                update_pipeline_mode("unsupported_mode", settings_path=settings_path)

    def test_reason_extraction_and_rejected_jobs_rendering_with_xss_escaping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "jobs_ledger.sqlite"
            settings_path = root / "settings.json"
            out_dir = root / "out"
            settings_path.write_text(
                json.dumps({"mode": "approval", "boards": []}),
                encoding="utf-8",
            )
            now_iso = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
            conn = connect(db_path)
            init_schema(conn)
            try:
                jobs = [
                    (1, "Acme", "Werkstudent AI", "https://example.com/1"),
                    (2, "Beta", "Student Dev", "https://example.com/2"),
                    (3, "Gamma", "Minijob <img onerror=x>", "https://example.com/3"),
                    (4, "Delta", "Senior Lead", "https://example.com/4"),
                    (5, "Epsilon", "Munich Onsite", "https://example.com/5"),
                    (6, "Zeta", "Declined Role", "https://example.com/6"),
                ]
                for jid, comp, title, url in jobs:
                    conn.execute(
                        """
                        INSERT INTO jobs (id, apply_url_key, apply_url, title_key, company, title,
                                          description, posted_day, first_seen_at, origin)
                        VALUES (?, ?, ?, ?, ?, ?, 'desc', ?, ?, 'arbeitnow')
                        """,
                        (jid, f"k-{jid}", url, f"tk-{jid}", comp, title, now_iso[:10], now_iso),
                    )
                    conn.execute(
                        """
                        INSERT INTO rank_state (job_id, rank_fingerprint, score, tier, chunk_count, ranked_at, first_seen_at)
                        VALUES (?, ?, 0.85, 'A', 1, ?, ?)
                        """,
                        (jid, f"rfp-{jid}", now_iso, now_iso),
                    )

                conn.execute(
                    "INSERT INTO eligibility (job_id, verdict, requirements_json, fingerprint, updated_at) VALUES (?, 'ELIGIBLE', ?, 'ai:1', ?)",
                    (1, json.dumps({"reason": "Matched student status and 100% remote DE."}), now_iso),
                )
                conn.execute(
                    "INSERT INTO eligibility (job_id, verdict, requirements_json, fingerprint, updated_at) VALUES (?, 'UNCLEAR', ?, 'ai:2', ?)",
                    (2, json.dumps({"reason": "Deutsch B1 may not satisfy 'gute Deutschkenntnisse'."}), now_iso),
                )
                conn.execute(
                    "INSERT INTO eligibility (job_id, verdict, requirements_json, fingerprint, updated_at) VALUES (?, 'ELIGIBLE', ?, 'ai:3', ?)",
                    (3, json.dumps({"reason": "Student role fits background."}), now_iso),
                )
                conn.execute(
                    "INSERT INTO eligibility (job_id, verdict, quote, requirements_json, fingerprint, updated_at) VALUES (?, 'INELIGIBLE', ?, ?, 'stage0:prefilter', ?)",
                    (4, "Madrid", json.dumps({"stage0_verdict": "INELIGIBLE", "exclusion_reasons": ["excluded_senior_or_executive_role", "excluded_location_outside_allowed"]}), now_iso),
                )
                conn.execute(
                    "INSERT INTO eligibility (job_id, verdict, quote, requirements_json, fingerprint, updated_at) VALUES (?, 'INELIGIBLE', ?, ?, 'ai:5', ?)",
                    (5, "Onsite Munich <script>bad()</script>", json.dumps({"reason": "Role requires onsite work in Munich <script>xss()</script>."}), now_iso),
                )
                conn.execute(
                    "INSERT INTO eligibility (job_id, verdict, requirements_json, fingerprint, updated_at) VALUES (?, 'ELIGIBLE', ?, 'ai:6', ?)",
                    (6, json.dumps({"reason": "Role passed Stage 5."}), now_iso),
                )

                conn.execute(
                    "INSERT INTO outputs (job_id, kind, status, included, path, body, created_at) VALUES (?, 'letter', 'approved', 1, '/tmp/1.docx', ?, ?)",
                    (1, json.dumps({"approval_decision": {"decision": "approved", "reason": "Gmail approval 2026-11-14T10:00:00Z"}}), now_iso),
                )
                conn.execute(
                    "INSERT INTO outputs (job_id, kind, status, included, path, body, created_at) VALUES (?, 'letter', 'pending_approval', 1, '/tmp/2.docx', ?, ?)",
                    (2, json.dumps({"same_family_degraded": True, "approval_required": True}), now_iso),
                )
                conn.execute(
                    "INSERT INTO outputs (job_id, kind, status, included, path, body, created_at) VALUES (?, 'letter', 'blocked', 0, '/tmp/3.json', ?, ?)",
                    (
                        3,
                        json.dumps(
                            {
                                "flag": "[[Check this]]",
                                "gate1": {"passed": False, "violations": [{"message": "English template text mixed into German letter"}]},
                                "gate2": {
                                    "passed": False,
                                    "summary": "Skipped Gate 2 pass because Gate 1 failed; export remains blocked.",
                                    "violations": [{"explanation": "Draft failed Gate 1 or was already marked export_blocked prior to Gate 2."}],
                                },
                            }
                        ),
                        now_iso,
                    ),
                )
                conn.execute(
                    "INSERT INTO outputs (job_id, kind, status, included, path, body, created_at) VALUES (?, 'letter', 'rejected', 0, '/tmp/6.docx', ?, ?)",
                    (6, json.dumps({"approval_decision": {"decision": "rejected", "reason": "Commute distance too far"}}), now_iso),
                )
                conn.commit()
            finally:
                conn.close()

            stats = collect_dashboard_stats(
                db_path=db_path,
                settings_path=settings_path,
                out_dir=out_dir,
                use_cache=False,
            )
            apps_by_id = {a["job_id"]: a for a in stats["applications"]}
            self.assertEqual(apps_by_id[1]["status_reason"], "Approved via Gmail")
            self.assertIn("remote DE", apps_by_id[1]["verdict_reason"])
            self.assertIn("UNCLEAR fit", apps_by_id[2]["status_reason"])
            self.assertIn("same-family AI critic", apps_by_id[2]["status_reason"])
            self.assertEqual(apps_by_id[3]["status_reason"], "English template text mixed into German letter")
            self.assertEqual(apps_by_id[6]["status_reason"], "Commute distance too far")

            rej_by_id = {r["job_id"]: r for r in stats["rejected_jobs"]}
            self.assertEqual(rej_by_id[5]["stage"], "ai")
            self.assertIn("onsite work in Munich", rej_by_id[5]["reason"])
            self.assertEqual(rej_by_id[4]["stage"], "stage0")
            self.assertIn("Senior / executive role", rej_by_id[4]["reason"])
            self.assertIn("Outside allowed locations", rej_by_id[4]["reason"])

            rendered = render_dashboard_html(stats)
            self.assertIn("Screened Out &amp; Rejected Jobs", rendered)
            self.assertIn("English template text mixed into German letter", rendered)
            self.assertIn("Commute distance too far", rendered)
            self.assertIn("AI Eligibility", rendered)
            self.assertIn("Stage 0 Filter", rendered)
            self.assertNotIn("<script>xss()</script>", rendered)
            self.assertIn("&lt;script&gt;xss()&lt;/script&gt;", rendered)
            self.assertNotRegex(rendered, r"[\u0600-\u06FF]")


if __name__ == "__main__":
    unittest.main()
