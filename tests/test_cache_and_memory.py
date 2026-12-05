"""Unit tests for smart bounded caching, SQL aggregation, backup throttling, and memory hygiene."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest import mock

import httpx

WORKSPACE_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = WORKSPACE_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from common.ledger import connect, init_schema  # noqa: E402
from common.models import JsonCompletionResult, RouterResponse, load_models_config  # noqa: E402
import dashboard_stats  # noqa: E402
import export_bundle  # noqa: E402
import ingest_jobs  # noqa: E402
import rerank_jobs  # noqa: E402
import run_pipeline  # noqa: E402
import score_jobs  # noqa: E402


class _StubStageRouter:
    def __init__(self) -> None:
        self.config = load_models_config(WORKSPACE_ROOT / "config" / "models.yaml")

    def reset_cycle_health(self) -> None:
        return None

    def invoke_role(
        self,
        conn: Any,
        role: str,
        messages: list[dict[str, str]],
        **_kwargs: Any,
    ) -> RouterResponse:
        return self.complete_json(conn, role, messages).response

    def complete_json(
        self,
        conn: Any,
        role: str,
        messages: list[dict[str, str]],
        **_kwargs: Any,
    ) -> JsonCompletionResult:
        _ = (conn, messages)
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


class CacheAndMemoryHygieneTests(unittest.TestCase):
    def setUp(self) -> None:
        dashboard_stats.clear_dashboard_cache()
        export_bundle.clear_sha256_cache()

    def tearDown(self) -> None:
        dashboard_stats.clear_dashboard_cache()
        export_bundle.clear_sha256_cache()

    def test_connect_sets_bounded_sqlite_memory_pragmas(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "pragmas.sqlite"
            conn = connect(db_path=db_path)
            try:
                cache_size = int(conn.execute("PRAGMA cache_size").fetchone()[0])
                temp_store = int(conn.execute("PRAGMA temp_store").fetchone()[0])
                self.assertEqual(cache_size, -2000)
                self.assertEqual(temp_store, 1)  # FILE
            finally:
                conn.close()

    def test_backup_path_none_skips_backup_ledger_in_stage_helpers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_path = tmp_dir / "stage.sqlite"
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
            facts_path.write_text(json.dumps({"facts_version": 1, "facts": facts_list}), encoding="utf-8")
            settings_obj = {
                "mode": "approval",
                "dailyCostCapUsd": 0,
                "dailyAiPassCap": 0,
                "maxJobsPerRun": 0,
                "freshness": {"maxAgeDays": 30, "ingestCooldownMinutes": 180},
                "scoring": {
                    "passageThreshold": 0,
                    "rerankPassageThreshold": 0,
                    "scoringPoolLimit": 0,
                    "topNCandidates": 0,
                },
                "cdxDiscovery": {"enabled": False},
                "boards": [],
            }
            settings_path.write_text(json.dumps(settings_obj), encoding="utf-8")

            now_utc = datetime.now(timezone.utc)
            today_day = now_utc.date().isoformat()
            conn = connect(db_path=db_path)
            try:
                init_schema(conn)
                with conn:
                    conn.execute(
                        """
                        INSERT INTO jobs (
                            apply_url_key, apply_url, title_key, company, title,
                            description, posted_at, posted_day, first_seen_at, origin
                        )
                        VALUES (?, ?, ?, 'Acme GmbH', 'Werkstudent Python', 'Python FastAPI backend', ?, ?, ?, 'arbeitnow')
                        """,
                        ("u1", "https://ex.com/1", "tk1", today_day, today_day, now_utc.isoformat()),
                    )
                    conn.execute(
                        """
                        INSERT INTO jobs (
                            apply_url_key, apply_url, title_key, company, title,
                            description, posted_at, posted_day, first_seen_at, origin
                        )
                        VALUES (?, ?, ?, 'Beta GmbH', 'Java Intern', 'Spring Boot SQL', ?, ?, ?, 'arbeitnow')
                        """,
                        ("u2", "https://ex.com/2", "tk2", today_day, today_day, now_utc.isoformat()),
                    )
                    # Insert rank_state rows so score_candidates selects both candidates.
                    conn.execute(
                        "INSERT INTO rank_state (job_id, first_seen_at) VALUES (1, ?)",
                        (now_utc.isoformat(),),
                    )
                    conn.execute(
                        "INSERT INTO rank_state (job_id, first_seen_at) VALUES (2, ?)",
                        (now_utc.isoformat(),),
                    )
                    # Pre-populate one chunk vector on job 1 to exercise streaming DB vector path.
                    conn.execute(
                        """
                        INSERT INTO job_chunks (job_id, idx, text, vec, chunk_count, embed_model, dimensions)
                        VALUES (1, 0, 'Python FastAPI backend', ?, 1, 'nvidia/llama-nemotron-embed-1b-v2', 4)
                        """,
                        (score_jobs.pack_vector([1.0, 0.0, 0.0, 0.0]),),
                    )
            finally:
                conn.close()

            with (
                mock.patch.object(ingest_jobs, "backup_ledger", side_effect=AssertionError("unexpected ingest backup")),
                mock.patch.object(score_jobs, "backup_ledger", side_effect=AssertionError("unexpected score backup")),
                mock.patch.object(rerank_jobs, "backup_ledger", side_effect=AssertionError("unexpected rerank backup")),
                mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "test-key"}),
            ):
                ing_res = ingest_jobs.run_ingest_cycle(
                    db_path=db_path,
                    backup_path=None,
                    settings_path=settings_path,
                    transport=httpx.MockTransport(lambda _r: httpx.Response(200, json=[])),
                    limiter_kwargs={"min_delay_s": 0.0, "max_delay_s": 0.0, "host_min_delays": {}},
                )
                self.assertIsNone(ing_res["backup_path"])

                score_res = score_jobs.score_candidates(
                    db_path=db_path,
                    backup_path=None,
                    settings_path=settings_path,
                    facts_path=facts_path,
                    passage_threshold=0,
                    embed_fn=lambda _c, items, _t, _m: [
                        [1.0, 0.0, 0.0, 0.0] if "Python" in txt or "Java" not in txt else [0.1, 0.9, 0.0, 0.0]
                        for txt in items
                    ],
                    persist_tiers=True,
                )
                self.assertEqual(score_res["candidate_jobs"], 2)
                self.assertEqual(score_res["selected"][0]["job_id"], 1)

                def fake_rerank_handler(request: httpx.Request) -> httpx.Response:
                    payload = json.loads(request.content.decode("utf-8"))
                    passages = payload.get("passages") or []
                    return httpx.Response(
                        200,
                        json={
                            "rankings": [
                                {"index": i, "logit": 5.0 - float(i)}
                                for i in range(len(passages))
                            ]
                        },
                    )

                rerank_res = rerank_jobs.rerank_candidates(
                    db_path=db_path,
                    backup_path=None,
                    settings_path=settings_path,
                    facts_path=facts_path,
                    models_path=WORKSPACE_ROOT / "config" / "models.yaml",
                    job_ids=[1, 2],
                    pack_limit=64,
                    transport=httpx.MockTransport(fake_rerank_handler),
                    persist=True,
                )
                self.assertEqual(rerank_res["reranked_count"], 2)

    def test_run_pipeline_throttles_backups_across_multiple_jobs_and_honors_none(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_path = tmp_dir / "pipeline.sqlite"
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
            facts_path.write_text(json.dumps({"facts_version": 1, "facts": facts_list}), encoding="utf-8")
            settings_obj = {
                "mode": "approval",
                "dailyCostCapUsd": 0,
                "dailyAiPassCap": 0,
                "maxJobsPerRun": 0,
                "freshness": {"maxAgeDays": 30, "ingestCooldownMinutes": 180},
                "scoring": {
                    "passageThreshold": 999,
                    "rerankPassageThreshold": 999,
                    "scoringPoolLimit": 0,
                    "topNCandidates": 0,
                },
                "cdxDiscovery": {"enabled": False},
                "boards": [],
            }
            settings_path.write_text(json.dumps(settings_obj), encoding="utf-8")
            _, rank_fp = score_jobs.build_profile_query(facts_list, settings_obj, facts_version=1)

            now_utc = datetime.now(timezone.utc)
            today_day = now_utc.date().isoformat()
            conn = connect(db_path=db_path)
            try:
                init_schema(conn)
                with conn:
                    for idx in range(1, 4):
                        conn.execute(
                            """
                            INSERT INTO jobs (
                                apply_url_key, apply_url, title_key, company, title,
                                description, posted_at, posted_day, first_seen_at, origin
                            )
                            VALUES (?, ?, ?, ?, 'Working Student Python Backend', 'Python FastAPI backend', ?, ?, ?, 'arbeitnow')
                            """,
                            (
                                f"u{idx}",
                                f"https://ex.com/{idx}",
                                f"t{idx}",
                                f"Co{idx} GmbH",
                                today_day,
                                today_day,
                                now_utc.isoformat(),
                            ),
                        )
                        conn.execute(
                            """
                            INSERT INTO rank_state (job_id, first_seen_at, ranked_at, tier, score, rank_fingerprint)
                            VALUES (?, ?, ?, 'A', 4.5, ?)
                            """,
                            (idx, now_utc.isoformat(), now_utc.isoformat(), rank_fp),
                        )
            finally:
                conn.close()

            backup_calls: list[Path | None] = []
            orig_backup = run_pipeline.backup_ledger

            def counting_backup(c: Any, backup_path: Any = None) -> Path:
                backup_calls.append(None if backup_path is None else Path(backup_path))
                return orig_backup(c, backup_path=backup_path)

            router = _StubStageRouter()

            # 1) --no-backup / backup_path=None triggers ZERO backups (no /tmp fallback).
            with (
                mock.patch.object(run_pipeline, "backup_ledger", side_effect=counting_backup),
                mock.patch.object(ingest_jobs, "backup_ledger", side_effect=AssertionError("ingest should not backup")),
                mock.patch.object(score_jobs, "backup_ledger", side_effect=AssertionError("score should not backup")),
                mock.patch.object(rerank_jobs, "backup_ledger", side_effect=AssertionError("rerank should not backup")),
            ):
                res_none = run_pipeline.run_pipeline(
                    mode="approval",
                    db_path=db_path,
                    backup_path=None,
                    out_dir=out_dir,
                    settings_path=settings_path,
                    facts_path=facts_path,
                    models_path=WORKSPACE_ROOT / "config" / "models.yaml",
                    template_md_path=WORKSPACE_ROOT / "template" / "cover-letter.template.md",
                    template_docx_path=WORKSPACE_ROOT / "template" / "cover_letter_template.docx",
                    rules_md_path=WORKSPACE_ROOT / "template" / "cover-letter.rules.md",
                    router=router,
                )
            self.assertEqual(len(backup_calls), 0)
            self.assertEqual(res_none["stages"]["stage6_export"]["exported_count"], 3)

            # Reset outputs and runs for backup_path=backup_path run across 3 jobs:
            conn2 = connect(db_path=db_path)
            try:
                with conn2:
                    conn2.execute("DELETE FROM outputs")
                    conn2.execute("DELETE FROM runs")
            finally:
                conn2.close()
            out_dir2 = tmp_dir / "out2"

            backup_calls.clear()
            with (
                mock.patch.object(run_pipeline, "backup_ledger", side_effect=counting_backup),
                mock.patch.object(export_bundle, "backup_ledger", side_effect=AssertionError("export_bundle must not backup per job")),
            ):
                res_backed = run_pipeline.run_pipeline(
                    mode="approval",
                    db_path=db_path,
                    backup_path=backup_path,
                    out_dir=out_dir2,
                    settings_path=settings_path,
                    facts_path=facts_path,
                    models_path=WORKSPACE_ROOT / "config" / "models.yaml",
                    template_md_path=WORKSPACE_ROOT / "template" / "cover-letter.template.md",
                    template_docx_path=WORKSPACE_ROOT / "template" / "cover_letter_template.docx",
                    rules_md_path=WORKSPACE_ROOT / "template" / "cover-letter.rules.md",
                    router=router,
                )
            self.assertEqual(res_backed["stages"]["stage6_export"]["exported_count"], 3)
            # Only final _close_run_record backup runs in fast multi-job cycle (NOT 3x per job = 9+ calls).
            self.assertLessEqual(len(backup_calls), 2)
            self.assertGreaterEqual(len(backup_calls), 1)
            self.assertTrue(backup_path.exists())

    def test_sha256_file_bounded_cache_eviction_and_invalidation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            target = tmp_dir / "sample.bin"
            target.write_bytes(b"version-1")

            h1 = export_bundle.sha256_file(target)
            # Second read hits metadata cache without opening the file.
            with mock.patch.object(Path, "open", side_effect=AssertionError("expected cache hit")):
                h2 = export_bundle.sha256_file(target)
            self.assertEqual(h1, h2)

            # Updating file contents invalidates cache automatically.
            target.write_bytes(b"version-2-updated")
            h3 = export_bundle.sha256_file(target)
            self.assertNotEqual(h1, h3)

            # Bounded capacity never exceeds _SHA256_CACHE_MAX_ENTRIES.
            for idx in range(export_bundle._SHA256_CACHE_MAX_ENTRIES + 8):
                extra = tmp_dir / f"extra_{idx}.bin"
                extra.write_bytes(f"payload-{idx}".encode("utf-8"))
                export_bundle.sha256_file(extra)
            self.assertLessEqual(
                len(export_bundle._SHA256_CACHE),
                export_bundle._SHA256_CACHE_MAX_ENTRIES,
            )

    def test_dashboard_stats_sql_aggregates_cache_invalidation_and_visibility_html(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_path = tmp_dir / "dash.sqlite"
            settings_path = tmp_dir / "settings.json"
            out_dir = tmp_dir / "out"
            (out_dir / "Tier_A").mkdir(parents=True, exist_ok=True)
            settings_path.write_text(
                json.dumps(
                    {
                        "mode": "approval",
                        "approval": {"pauseForGmail": True},
                        "freshness": {"maxAgeDays": 30, "timezone": "Europe/Berlin"},
                        "boards": [{"id": "remotive", "type": "api"}],
                    }
                ),
                encoding="utf-8",
            )

            now_utc = datetime.now(timezone.utc)
            today_day = now_utc.date().isoformat()
            stale_day = (now_utc - timedelta(days=45)).date().isoformat()
            conn = connect(db_path=db_path)
            try:
                init_schema(conn)
                with conn:
                    # Job 1: open, Tier A, AI ELIGIBLE, approved output
                    conn.execute(
                        """
                        INSERT INTO jobs (id, apply_url_key, apply_url, title_key, company, title, description, posted_at, posted_day, first_seen_at, origin)
                        VALUES (1, 'k1', 'https://ex.com/1', 't1', 'C1', 'J1', 'D1', ?, ?, ?, 'remotive')
                        """,
                        (today_day, today_day, now_utc.isoformat()),
                    )
                    conn.execute("INSERT INTO rank_state (job_id, first_seen_at, tier) VALUES (1, ?, 'A')", (now_utc.isoformat(),))
                    conn.execute(
                        "INSERT INTO eligibility (job_id, updated_at, verdict, fingerprint) VALUES (1, ?, 'ELIGIBLE', 'ai:1')",
                        (now_utc.isoformat(),),
                    )
                    conn.execute(
                        "INSERT INTO outputs (job_id, kind, path, included, status, created_at) VALUES (1, 'letter', '', 1, 'approved', ?)",
                        (now_utc.isoformat(),),
                    )
                    conn.execute(
                        "INSERT INTO job_listings (source_id, external_id, job_id, listing_url, first_seen_at, last_seen_at) VALUES ('remotive', 'e1', 1, 'https://ex.com/1', ?, ?)",
                        (now_utc.isoformat(), now_utc.isoformat()),
                    )

                    # Job 2: open, Tier B, pending AI (not evaluated yet)
                    conn.execute(
                        """
                        INSERT INTO jobs (id, apply_url_key, apply_url, title_key, company, title, description, posted_at, posted_day, first_seen_at, origin)
                        VALUES (2, 'k2', 'https://ex.com/2', 't2', 'C2', 'J2', 'D2', ?, ?, ?, 'arbeitnow')
                        """,
                        (today_day, today_day, now_utc.isoformat()),
                    )
                    conn.execute("INSERT INTO rank_state (job_id, first_seen_at, tier) VALUES (2, ?, 'B')", (now_utc.isoformat(),))
                    conn.execute(
                        "INSERT INTO job_listings (source_id, external_id, job_id, listing_url, first_seen_at, last_seen_at) VALUES ('remotive', 'e2', 2, 'https://ex.com/2', ?, ?)",
                        (now_utc.isoformat(), now_utc.isoformat()),
                    )

                    # Job 3: open, Tier A, UNCLEAR, no output -> counts in stage6_pending_export
                    conn.execute(
                        """
                        INSERT INTO jobs (id, apply_url_key, apply_url, title_key, company, title, description, posted_at, posted_day, first_seen_at, origin)
                        VALUES (3, 'k3', 'https://ex.com/3', 't3', 'C3', 'J3', 'D3', ?, ?, ?, 'remotive')
                        """,
                        (today_day, today_day, now_utc.isoformat()),
                    )
                    conn.execute("INSERT INTO rank_state (job_id, first_seen_at, tier) VALUES (3, ?, 'A')", (now_utc.isoformat(),))
                    conn.execute(
                        "INSERT INTO eligibility (job_id, updated_at, verdict, fingerprint) VALUES (3, ?, 'UNCLEAR', 'ai:3')",
                        (now_utc.isoformat(),),
                    )

                    # Job 4: closed stage0 rejected + stale Tier C pending shouldn't count in open pending AI
                    conn.execute(
                        """
                        INSERT INTO jobs (id, apply_url_key, apply_url, title_key, company, title, description, posted_at, posted_day, closed_at, first_seen_at, origin)
                        VALUES (4, 'k4', 'https://ex.com/4', 't4', 'C4', 'J4', 'D4', ?, ?, ?, ?, '')
                        """,
                        (stale_day, stale_day, now_utc.isoformat(), now_utc.isoformat()),
                    )
                    conn.execute("INSERT INTO rank_state (job_id, first_seen_at, tier) VALUES (4, ?, NULL)", (now_utc.isoformat(),))
                    conn.execute(
                        "INSERT INTO eligibility (job_id, updated_at, verdict, fingerprint) VALUES (4, ?, 'INELIGIBLE', 'stage0:1')",
                        (now_utc.isoformat(),),
                    )
            finally:
                conn.close()

            stats = dashboard_stats.collect_dashboard_stats(
                db_path=db_path, settings_path=settings_path, out_dir=out_dir
            )
            ov = stats["overview"]
            self.assertEqual(ov["total_jobs"], 4)
            self.assertEqual(ov["open_jobs"], 3)
            self.assertEqual(ov["closed_or_expired"], 1)
            self.assertEqual(ov["prefilter_rejected"], 1)
            self.assertEqual(ov["prefilter_passed"], 3)
            self.assertEqual(ov["ai_evaluated_total"], 2)
            self.assertEqual(ov["ai_eligible"], 1)
            self.assertEqual(ov["ai_unclear"], 1)
            self.assertEqual(ov["tiers_total"], {"A": 2, "B": 1, "C": 0, "other": 1})
            self.assertEqual(ov["tiers_open"], {"A": 2, "B": 1, "C": 0, "other": 0})
            self.assertEqual(ov["pending_ai_total"], 1)
            self.assertEqual(ov["pending_ai_by_tier"], {"A": 0, "B": 1, "C": 0})
            self.assertEqual(ov["stage6_pending_export"], 1)
            self.assertEqual(ov["outputs"]["approved"], 1)

            # Repeat call hits bounded cache without opening SQLite.
            with mock.patch.object(dashboard_stats, "_open_readonly_db", side_effect=AssertionError("expected cache hit")):
                stats_cached = dashboard_stats.collect_dashboard_stats(
                    db_path=db_path, settings_path=settings_path, out_dir=out_dir
                )
            self.assertEqual(stats_cached["generated_at_utc"], stats["generated_at_utc"])

            # Mutating returned copy must NOT poison cache.
            stats_cached["overview"]["total_jobs"] = 99999

            # DB mutation invalidates cache automatically.
            conn_mut = connect(db_path=db_path)
            try:
                with conn_mut:
                    conn_mut.execute(
                        "UPDATE outputs SET status = 'rejected' WHERE job_id = 1"
                    )
            finally:
                conn_mut.close()

            stats_after_db = dashboard_stats.collect_dashboard_stats(
                db_path=db_path, settings_path=settings_path, out_dir=out_dir
            )
            self.assertEqual(stats_after_db["overview"]["total_jobs"], 4)
            self.assertEqual(stats_after_db["overview"]["outputs"]["approved"], 0)
            self.assertEqual(stats_after_db["overview"]["outputs"]["rejected"], 1)

            # Settings mutation invalidates cache automatically.
            settings_path.write_text(
                json.dumps(
                    {
                        "mode": "auto",
                        "approval": {"pauseForGmail": True},
                        "freshness": {"maxAgeDays": 30, "timezone": "Europe/Berlin"},
                        "boards": [{"id": "remotive", "type": "api"}],
                    }
                ),
                encoding="utf-8",
            )
            stats_after_settings = dashboard_stats.collect_dashboard_stats(
                db_path=db_path, settings_path=settings_path, out_dir=out_dir
            )
            self.assertEqual(stats_after_settings["overview"]["caps_config"]["modeProfile"], "auto_smart")

            # Bounded eviction caps _DASHBOARD_CACHE at 2 entries.
            for idx in range(4):
                alt_out = tmp_dir / f"out_{idx}"
                alt_out.mkdir(parents=True, exist_ok=True)
                dashboard_stats.collect_dashboard_stats(
                    db_path=db_path, settings_path=settings_path, out_dir=alt_out
                )
            self.assertLessEqual(
                len(dashboard_stats._DASHBOARD_CACHE),
                dashboard_stats._DASHBOARD_CACHE_MAX_ENTRIES,
            )

            html_doc = dashboard_stats.render_dashboard_html(stats_after_settings)
            self.assertIn("Auto-refresh (30s)", html_doc)
            self.assertIn("Auto-refresh ON (30s)", html_doc)
            self.assertIn("visibilitychange", html_doc)
            self.assertIn("document.hidden", html_doc)
            self.assertIn("ERROR_POLL_MS = 60000", html_doc)


if __name__ == "__main__":
    unittest.main()
