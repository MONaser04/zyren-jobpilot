"""Tests for dynamic model failover, half-open circuit breaker, retries & partial outage recovery."""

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

from common.ledger import connect, init_schema
from common.models import (
    InvalidModelRequestError,
    JsonCompletionResult,
    ModelRouter,
    RouterResponse,
    UpstreamUnavailableError,
    load_models_config,
)
from common.ratelimit import NimAuthError
from critic_letter import audit_cover_letter
from draft_letter import DraftLetterResult, draft_cover_letter, repair_draft_with_feedback
from eligibility import analyze_job_eligibility, run_eligibility_batch
from rerank_jobs import post_rerank_request
from run_pipeline import run_pipeline
from score_jobs import build_profile_query, call_nvidia_embeddings


class _NoopLimiter:
    """Fast in-memory NimLimiter substitute for deterministic unit tests."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def acquire(self, conn: sqlite3.Connection) -> None:
        _ = conn

    def record_call(self, conn: sqlite3.Connection, bucket: str) -> None:
        _ = conn
        self.calls.append(bucket)

    @staticmethod
    def backoff_delay(attempt: int) -> float:
        _ = attempt
        return 0.01


def _chat_ok(payload: dict[str, Any]) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(payload)}}],
            "usage": {"prompt_tokens": 15, "completion_tokens": 12},
        },
    )


def _valid_draft_payload(*, missing_fact: bool = False) -> dict[str, Any]:
    hook = (
        "As a Master Computer Science student with Python FastAPI experience, I apply here."
        if missing_fact
        else "As a Master Computer Science student with Python FastAPI experience, I apply here [FACT-1]."
    )
    return {
        "language": "en",
        "slots": {
            "company_name": "Alpha GmbH",
            "department_name": "Engineering",
            "contact_person": "Hiring Team",
            "company_street": "Main St 1",
            "postal_code": "10115",
            "city": "Berlin",
            "current_date": "14.11.2026",
            "job_title": "Working Student Python Backend",
            "reference_and_source_line": "Working Student",
            "salutation": "Dear Hiring Team,",
            "opening_hook": hook,
            "academic_skill_bridge": "My Computer Science background builds on Python and FastAPI backend engineering [FACT-1].",
            "practical_experience_paragraph": "My practical backend engineering experience centers on Python and FastAPI [FACT-1].",
            "company_fit_value_paragraph": "This Python and FastAPI backend engineering experience aligns directly [FACT-1].",
            "closing_availability_and_cta": "I look forward to your response.",
        },
        "missing_requirements": [],
    }


def _valid_eligibility_payload(*, bad_fact_id: bool = False) -> dict[str, Any]:
    return {
        "eligibility_verdict": "ELIGIBLE",
        "disqualifier_quote": None,
        "reason": "Python background confirmed.",
        "requirements": [
            {
                "requirement": "Python",
                "kind": "must_have",
                "status": "met",
                "fact_ids": ["FACT-999"] if bad_fact_id else ["FACT-1"],
                "quote": None,
            }
        ],
    }


def _base_facts() -> list[dict[str, Any]]:
    return [
        {
            "id": "FACT-1",
            "text": "Master Computer Science student with Working student Python and FastAPI backend engineering experience.",
            "confirmed": True,
            "source": "cv",
        }
    ]


def _base_settings() -> dict[str, Any]:
    return {
        "mode": "auto_if_clean",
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


class ModelResilienceTests(unittest.TestCase):
    """Verify dynamic multi-model resilience without losing safety flags or cross-family rules."""

    def setUp(self) -> None:
        self._prev_api_key = os.environ.get("NVIDIA_API_KEY")
        os.environ["NVIDIA_API_KEY"] = "nvapi-test-key"

    def tearDown(self) -> None:
        if self._prev_api_key is None:
            os.environ.pop("NVIDIA_API_KEY", None)
        else:
            os.environ["NVIDIA_API_KEY"] = self._prev_api_key

    def _new_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        init_schema(conn)
        return conn

    def test_cooldown_circuit_breaker_half_open_and_exponential_backoff(self) -> None:
        now = [100.0]
        sleeps: list[float] = []
        called_models: list[str] = []
        minimax_up = [False]

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            model = body["model"]
            called_models.append(model)
            if model == "minimaxai/minimax-m3.1-flash":
                if minimax_up[0]:
                    return _chat_ok({"ok": True})
                return httpx.Response(503, text="upstream busy")
            return _chat_ok({"ok": True})

        router = ModelRouter(
            load_models_config(WORKSPACE_ROOT / "config" / "models.yaml"),
            limiter=_NoopLimiter(),
            transport=httpx.MockTransport(handler),
            congestion_threshold=2,
            breaker_cooldown_seconds=45.0,
            max_breaker_cooldown_seconds=240.0,
            clock_fn=lambda: now[0],
            sleep_fn=sleeps.append,
        )
        conn = self._new_conn()
        try:
            msgs = [{"role": "user", "content": "test"}]
            # Call 1 & 2: minimax 503 x2 -> fast failover to mistralai; 2nd 503 trips breaker (45s).
            r1 = router.invoke_role(conn, "analyzer", msgs)
            self.assertEqual(r1.model_used, "mistralai/mistral-large-4-1t-a52b")
            self.assertNotIn("minimaxai/minimax-m3.1-flash", router.degraded_models)

            r2 = router.invoke_role(conn, "analyzer", msgs)
            self.assertEqual(r2.model_used, "mistralai/mistral-large-4-1t-a52b")
            self.assertIn("minimaxai/minimax-m3.1-flash", router.degraded_models)

            # Call 3 at t=110s: minimax skipped without network call via circuit breaker.
            now[0] = 110.0
            called_models.clear()
            r3 = router.invoke_role(conn, "analyzer", msgs)
            self.assertEqual(r3.model_used, "mistralai/mistral-large-4-1t-a52b")
            self.assertEqual(called_models, ["mistralai/mistral-large-4-1t-a52b"])
            self.assertTrue(
                any(a.get("action") == "skipped_circuit_breaker" for a in r3.attempts)
            )

            # t=146s (past 45s cooldown): half-open probe tries minimax; 1 failure re-trips 90s!
            now[0] = 146.0
            self.assertNotIn("minimaxai/minimax-m3.1-flash", router.degraded_models)
            called_models.clear()
            r4 = router.invoke_role(conn, "analyzer", msgs)
            self.assertEqual(r4.model_used, "mistralai/mistral-large-4-1t-a52b")
            self.assertEqual(
                called_models, ["minimaxai/minimax-m3.1-flash", "mistralai/mistral-large-4-1t-a52b"]
            )
            self.assertIn("minimaxai/minimax-m3.1-flash", router.degraded_models)

            # Still cooling at 146 + 80 = 226s (< 90s doubled cooldown).
            now[0] = 226.0
            self.assertIn("minimaxai/minimax-m3.1-flash", router.degraded_models)

            # At 237s (> 146 + 90): minimax recovers -> HTTP 200 clears all breaker state!
            now[0] = 237.0
            minimax_up[0] = True
            r5 = router.invoke_role(conn, "analyzer", msgs)
            self.assertEqual(r5.model_used, "minimaxai/minimax-m3.1-flash")
            self.assertEqual(router.congestion_counts, {})
            self.assertEqual(router.degraded_models, set())
            self.assertEqual(sleeps, [])
        finally:
            conn.close()

    def test_recovery_wave_and_single_candidate_critic_retry_with_retry_after(self) -> None:
        sleeps: list[float] = []
        attempts_by_model: dict[str, int] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            model = body["model"]
            attempts_by_model[model] = attempts_by_model.get(model, 0) + 1
            # Drafter Pass 1 fails across all 3 models, Pass 2 wave 1 succeeds on mistralai!
            if model == "mistralai/mistral-large-4-1t-a52b":
                if attempts_by_model[model] == 1:
                    return httpx.Response(503, text="wave 1 busy")
                return _chat_ok(_valid_draft_payload())
            if model == "minimaxai/minimax-m3.1-flash":
                return httpx.Response(502, text="bad gateway")
            # Critic single-model: first call returns 503 Retry-After=3, second returns 200!
            if attempts_by_model[model] <= 2:
                return httpx.Response(503, headers={"Retry-After": "3"}, text="busy")
            return _chat_ok({"passed": True, "violations": [], "summary": "Clean."})

        router = ModelRouter(
            load_models_config(WORKSPACE_ROOT / "config" / "models.yaml"),
            limiter=_NoopLimiter(),
            transport=httpx.MockTransport(handler),
            sleep_fn=sleeps.append,
        )
        conn = self._new_conn()
        try:
            # Multi-model Pass 1 -> all 3 congested once -> Pass 2 recovery wave sleeps & recovers!
            draft_resp = router.invoke_role(
                conn, "drafter", [{"role": "user", "content": "draft"}]
            )
            self.assertEqual(draft_resp.model_used, "mistralai/mistral-large-4-1t-a52b")
            self.assertEqual(len(sleeps), 1)
            self.assertTrue(
                any(a.get("action") == "recovery_wave_backoff" for a in draft_resp.attempts)
            )
            self.assertNotIn("mistralai/mistral-large-4-1t-a52b", router.congestion_counts)
            self.assertEqual(router.degraded_models, set())

            # Single-candidate critic preserves cross-family isolation (allow_fallback=False) & retries 503 with Retry-After!
            sleeps.clear()
            attempts_by_model["nvidia/nemotron-3.5-super-vl-120b-a12b"] = 1  # next call is #2 (503 Retry-After=3) -> #3 (200)
            critic_resp = router.invoke_role(
                conn,
                "critic",
                [{"role": "user", "content": "audit"}],
                pinned_model="nvidia/nemotron-3.5-super-vl-120b-a12b",
                allow_fallback=False,
            )
            self.assertEqual(critic_resp.model_used, "nvidia/nemotron-3.5-super-vl-120b-a12b")
            self.assertEqual(sleeps, [3.0])
            self.assertTrue(
                any(a.get("action") == "same_model_retry_congestion" for a in critic_resp.attempts)
            )
        finally:
            conn.close()

    def test_draft_gate1_repair_and_repair_feedback_failover_keep_safety_flags(self) -> None:
        now = [100.0]
        sleeps: list[float] = []
        call_seq: list[tuple[str, str]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            model = body["model"]
            last_msg = body["messages"][-1]["content"]
            call_seq.append((model, last_msg[:40]))

            # Mistral fails twice to enter cooldown before draft_cover_letter.
            if model == "mistralai/mistral-large-4-1t-a52b":
                return httpx.Response(503, text="mistral overloaded")
            if model == "minimaxai/minimax-m3.1-flash":
                # Gate 1 initial draft misses [FACT-1] so repair pass is triggered;
                # Gate 1 repair and Gate 2 repair hit 503 on minimax -> fail over to nemotron!
                if (
                    "FAILED Gate 1 deterministic checks" in last_msg
                    or "The independent Gate 2 Critic audited" in last_msg
                ):
                    return httpx.Response(503, text="minimax transiently congested during repair")
                return _chat_ok(_valid_draft_payload(missing_fact=True))
            # 3rd fallback nemotron succeeds cleanly on repair!
            return _chat_ok(_valid_draft_payload(missing_fact=False))

        router = ModelRouter(
            load_models_config(WORKSPACE_ROOT / "config" / "models.yaml"),
            limiter=_NoopLimiter(),
            transport=httpx.MockTransport(handler),
            congestion_threshold=2,
            breaker_cooldown_seconds=45.0,
            clock_fn=lambda: now[0],
            sleep_fn=sleeps.append,
        )
        conn = self._new_conn()
        try:
            # Trip mistral breaker explicitly via two congested calls (reproducing exact crash setup!).
            router.invoke_role(conn, "drafter", [{"role": "user", "content": "warmup1"}])
            router.invoke_role(conn, "drafter", [{"role": "user", "content": "warmup2"}])
            self.assertIn("mistralai/mistral-large-4-1t-a52b", router.degraded_models)

            job = {
                "id": 1,
                "title": "Working Student Python Backend",
                "company": "Alpha GmbH",
                "description": "Python FastAPI working student role in Berlin.",
                "apply_url": "https://ex.com/1",
            }
            draft_res = draft_cover_letter(
                conn,
                job,
                router=router,
                settings=_base_settings(),
                confirmed_facts=_base_facts(),
                template_md_path=WORKSPACE_ROOT / "template" / "cover-letter.template.md",
                rules_md_path=WORKSPACE_ROOT / "template" / "cover-letter.rules.md",
                models_path=WORKSPACE_ROOT / "config" / "models.yaml",
                persist=False,
            )
            self.assertTrue(draft_res.gate1_passed)
            self.assertTrue(draft_res.repair_retry_used)
            self.assertEqual(draft_res.model_used, "nvidia/nemotron-3.5-super-vl-120b-a12b")
            self.assertEqual(draft_res.primary_model, "mistralai/mistral-large-4-1t-a52b")
            self.assertTrue(draft_res.fallback_used)
            self.assertTrue(draft_res.same_family_degraded)
            self.assertTrue(draft_res.approval_required)

            # Now test Gate 2 repair_draft_with_feedback when prior_draft model hits 503 too:
            # Prior draft was by mistral (now reset/active in half-open or minimax), then repair hits 503 -> falls back cleanly.
            router.reset_cycle_health()
            prior_same_flags = DraftLetterResult(
                job_id=1,
                language="en",
                posting_requests_salary=False,
                slots=draft_res.slots,
                cited_fact_ids=["FACT-1"],
                gaps=[],
                gate1=draft_res.gate1,
                gate1_passed=True,
                export_blocked=False,
                flag=None,
                repair_retry_used=False,
                json_retry_used=False,
                model_used="mistralai/mistral-large-4-1t-a52b",
                primary_model="mistralai/mistral-large-4-1t-a52b",
                fallback_used=False,
                same_family_degraded=False,
                approval_required=False,
                attempts=[],
                usage={},
            )
            repaired = repair_draft_with_feedback(
                conn,
                job,
                prior_same_flags,
                [{"code": "CLARITY", "message": "Make fit clearer."}],
                router=router,
                settings=_base_settings(),
                confirmed_facts=_base_facts(),
                template_md_path=WORKSPACE_ROOT / "template" / "cover-letter.template.md",
                rules_md_path=WORKSPACE_ROOT / "template" / "cover-letter.rules.md",
                models_path=WORKSPACE_ROOT / "config" / "models.yaml",
                persist=False,
            )
            self.assertTrue(repaired.gate1_passed)
            self.assertTrue(repaired.repair_retry_used)
            self.assertEqual(repaired.model_used, "nvidia/nemotron-3.5-super-vl-120b-a12b")
            self.assertTrue(repaired.fallback_used)
            self.assertTrue(repaired.same_family_degraded)
            self.assertTrue(repaired.approval_required)
        finally:
            conn.close()

    def test_complete_json_and_eligibility_fact_id_repair_failover_and_404_429(self) -> None:
        sleeps: list[float] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            model = body["model"]
            last_msg = body["messages"][-1]["content"]

            if "test_404_429" in body["messages"][0]["content"]:
                if model == "minimaxai/minimax-m3.1-flash":
                    return httpx.Response(404, text="model endpoint removed")
                if model == "mistralai/mistral-large-4-1t-a52b":
                    return httpx.Response(429, headers={"Retry-After": "30"}, text="quota pace")
                return _chat_ok({"ok": True})

            if "json_retry_case" in body["messages"][0]["content"]:
                if model == "minimaxai/minimax-m3.1-flash":
                    if "failed strict JSON" in last_msg:
                        return httpx.Response(503, text="congested on json retry")
                    return httpx.Response(
                        200,
                        json={"choices": [{"finish_reason": "stop", "message": {"content": "NOT JSON"}}]},
                    )
                return _chat_ok({"verdict": "ok"})

            # Eligibility FACT-ID retry case: initial minimax emits bad FACT-999, retry hits 503 -> mistral fixes!
            if model == "minimaxai/minimax-m3.1-flash":
                if "unknown or unconfirmed FACT ID" in last_msg:
                    return httpx.Response(503, text="congested on fact repair")
                return _chat_ok(_valid_eligibility_payload(bad_fact_id=True))
            return _chat_ok(_valid_eligibility_payload(bad_fact_id=False))

        router = ModelRouter(
            load_models_config(WORKSPACE_ROOT / "config" / "models.yaml"),
            limiter=_NoopLimiter(),
            transport=httpx.MockTransport(handler),
            sleep_fn=sleeps.append,
        )
        conn = self._new_conn()
        try:
            # 1) 404 fast permanent trip + 429 Retry-After=30s fast failover (0s sleep!).
            fast_resp = router.invoke_role(
                conn, "analyzer", [{"role": "user", "content": "test_404_429"}]
            )
            self.assertEqual(fast_resp.model_used, "nvidia/nemotron-3.5-super-vl-120b-a12b")
            self.assertIn("minimaxai/minimax-m3.1-flash", router.degraded_models)
            self.assertEqual(sleeps, [])

            # 2) complete_json retry failover on 503 preserves retry_used + fallback_used.
            router.reset_cycle_health()
            jres = router.complete_json(
                conn,
                "analyzer",
                [{"role": "user", "content": "json_retry_case"}],
                schema={"type": "object", "required": ["verdict"], "properties": {"verdict": {"type": "string"}}, "additionalProperties": False},
            )
            self.assertEqual(jres.parsed, {"verdict": "ok"})
            self.assertTrue(jres.retry_used)
            self.assertTrue(jres.response.fallback_used)
            self.assertEqual(jres.response.model_used, "mistralai/mistral-large-4-1t-a52b")

            # 3) Eligibility FACT-ID repair failover on 503.
            router.reset_cycle_health()
            job = {
                "id": 10,
                "title": "Working Student Python",
                "company": "Beta GmbH",
                "description": (
                    "We are hiring working students with Python and FastAPI backend engineering experience "
                    "to support our engineering platform in Berlin."
                ),
                "apply_url": "https://ex.com/10",
            }
            eli_res = analyze_job_eligibility(
                conn,
                job,
                router=router,
                settings=_base_settings(),
                confirmed_facts=_base_facts(),
                facts_version=1,
                persist=False,
                record_ai_pass=False,
            )
            self.assertEqual(eli_res.verdict, "ELIGIBLE")
            self.assertTrue(eli_res.retry_used)
            self.assertTrue(eli_res.fallback_used)
            self.assertEqual(eli_res.model_used, "mistralai/mistral-large-4-1t-a52b")
        finally:
            conn.close()

    def test_retrieval_retries_502_504_retry_after_and_raises_nim_auth_on_401(self) -> None:
        conn = self._new_conn()
        embed_attempts = 0
        rerank_attempts = 0
        sleep_calls: list[float] = []

        def embed_handler(_request: httpx.Request) -> httpx.Response:
            nonlocal embed_attempts
            embed_attempts += 1
            if embed_attempts == 1:
                return httpx.Response(502, text="bad gateway")
            if embed_attempts == 2:
                return httpx.Response(504, headers={"Retry-After": "2"}, text="gateway timeout")
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1, 0.2]}]})

        def rerank_handler(request: httpx.Request) -> httpx.Response:
            nonlocal rerank_attempts
            rerank_attempts += 1
            body = json.loads(request.content.decode("utf-8"))
            if body["query"]["text"] == "auth-fail":
                return httpx.Response(401, text="bad key")
            if rerank_attempts == 1:
                return httpx.Response(504, headers={"Retry-After": "3"}, text="timeout")
            return httpx.Response(
                200,
                json={"rankings": [{"index": 0, "logit": 0.9}], "usage": {"prompt_tokens": 10}},
            )

        try:
            with patch("score_jobs.time.sleep", side_effect=sleep_calls.append):
                vecs = call_nvidia_embeddings(
                    conn,
                    ["python job"],
                    input_type="passage",
                    limiter=_NoopLimiter(),
                    transport=httpx.MockTransport(embed_handler),
                )
            self.assertEqual(vecs, [[0.1, 0.2]])
            self.assertEqual(embed_attempts, 3)
            self.assertEqual(sleep_calls[-1], 2.0)

            sleep_calls.clear()
            with httpx.Client(transport=httpx.MockTransport(rerank_handler)) as client:
                with patch("rerank_jobs.time.sleep", side_effect=sleep_calls.append):
                    out = post_rerank_request(
                        conn,
                        client,
                        {"Authorization": "Bearer test"},
                        query_text="python query",
                        passage_texts=["python passage"],
                        limiter=_NoopLimiter(),
                    )
                    self.assertEqual(out["logits"], [0.9])
                    self.assertEqual(sleep_calls, [3.0])

                    with self.assertRaises(NimAuthError):
                        post_rerank_request(
                            conn,
                            client,
                            {"Authorization": "Bearer test"},
                            query_text="auth-fail",
                            passage_texts=["python passage"],
                            limiter=_NoopLimiter(),
                        )
        finally:
            conn.close()

    def test_pipeline_partial_outage_delivers_completed_bundles_and_isolates_400(self) -> None:
        class _ScriptedWaveRouter:
            def __init__(self, *, mode: str) -> None:
                self.mode = mode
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
                if self.mode == "all_out":
                    raise UpstreamUnavailableError("All models congested from start")
                if "BadFormatCo" in user_txt:
                    raise InvalidModelRequestError("Model rejected malformed posting with HTTP 400")
                if "OutageWaveBCo" in user_txt:
                    raise UpstreamUnavailableError("All models congested on Wave B")

                if role == "analyzer":
                    payload: dict[str, Any] = _valid_eligibility_payload()
                    model = "minimaxai/minimax-m3.1-flash"
                elif role == "drafter":
                    payload = _valid_draft_payload()
                    model = "mistralai/mistral-large-4-1t-a52b"
                else:
                    payload = {"passed": True, "violations": [], "summary": "Clean."}
                    model = "nvidia/nemotron-3.5-super-vl-120b-a12b"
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
                    usage={"prompt_tokens": 10, "completion_tokens": 10},
                    attempts=[],
                )
                return JsonCompletionResult(parsed=payload, violations=[], response=resp, retry_used=False)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db_path = tmp_dir / "ledger.sqlite"
            backup_path = tmp_dir / "backup.sqlite"
            out_dir = tmp_dir / "out"
            facts_path = tmp_dir / "facts.json"
            settings_path = tmp_dir / "settings.json"

            facts_list = _base_facts()
            facts_path.write_text(json.dumps({"facts_version": 1, "facts": facts_list}), encoding="utf-8")
            settings_obj = _base_settings()
            settings_path.write_text(json.dumps(settings_obj), encoding="utf-8")
            _, rank_fp = build_profile_query(facts_list, settings_obj, facts_version=1)

            now_utc = datetime.now(timezone.utc)
            today = now_utc.date().isoformat()
            conn = connect(db_path=db_path)
            try:
                init_schema(conn)
                with conn:
                    for jid, comp, tier, score in (
                        (1, "AlphaCo", "A", 1.2),
                        (2, "BadFormatCo", "A", 1.1),
                        (3, "OutageWaveBCo", "B", 0.8),
                        (4, "NeverReachedTierC", "C", 0.4),
                    ):
                        conn.execute(
                            """
                            INSERT INTO jobs (apply_url_key, apply_url, title_key, company, title, description, posted_at, posted_day, first_seen_at, origin)
                            VALUES (?, ?, ?, ?, 'Working Student Python', 'We are hiring working students with Python and FastAPI backend engineering experience in Berlin.', ?, ?, ?, 'arbeitnow')
                            """,
                            (f"u{jid}", f"https://ex.com/{jid}", f"t{jid}", comp, today, today, now_utc.isoformat()),
                        )
                        conn.execute(
                            """
                            INSERT INTO rank_state (job_id, score, tier, ranked_at, rank_fingerprint, first_seen_at)
                            VALUES (?, ?, ?, ?, ?, ?)
                            """,
                            (jid, score, tier, now_utc.isoformat(), rank_fp, now_utc.isoformat()),
                        )
            finally:
                conn.close()

            # Case 1: Job 1 exports cleanly, Job 2 (400) is isolated cleanly in failed_jobs,
            # Job 3 (Wave B) hits total upstream outage -> halts BEFORE Wave C and still delivers Job 1!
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
                router=_ScriptedWaveRouter(mode="partial"),
            )
            self.assertTrue(res["ok"])
            self.assertTrue(res["partial_upstream_outage"])
            self.assertEqual(len(res["exported_bundles"]), 1)
            self.assertEqual(res["exported_bundles"][0]["job_id"], 1)
            self.assertEqual(res["stages"]["stage5_eligibility"]["failed_count"], 1)
            self.assertEqual(res["failed_jobs"][0]["job_id"], 2)

            # Case 2: Total outage with 0 completed bundles MUST still raise UpstreamUnavailableError loudly.
            db2 = tmp_dir / "ledger2.sqlite"
            conn2 = connect(db_path=db2)
            try:
                init_schema(conn2)
                with conn2:
                    conn2.execute(
                        """
                        INSERT INTO jobs (apply_url_key, apply_url, title_key, company, title, description, posted_at, posted_day, first_seen_at, origin)
                        VALUES ('z1', 'https://ex.com/z1', 'zt1', 'OnlyCo', 'Working Student Python', 'Python FastAPI backend engineering.', ?, ?, ?, 'arbeitnow')
                        """,
                        (today, today, now_utc.isoformat()),
                    )
                    conn2.execute(
                        "INSERT INTO rank_state (job_id, score, tier, ranked_at, rank_fingerprint, first_seen_at) VALUES (1, 1.0, 'A', ?, ?, ?)",
                        (now_utc.isoformat(), rank_fp, now_utc.isoformat()),
                    )
            finally:
                conn2.close()

            with self.assertRaises(UpstreamUnavailableError):
                run_pipeline(
                    mode="approval",
                    db_path=db2,
                    backup_path=None,
                    out_dir=tmp_dir / "out2",
                    settings_path=settings_path,
                    facts_path=facts_path,
                    models_path=WORKSPACE_ROOT / "config" / "models.yaml",
                    template_md_path=WORKSPACE_ROOT / "template" / "cover-letter.template.md",
                    template_docx_path=WORKSPACE_ROOT / "template" / "cover_letter_template.docx",
                    rules_md_path=WORKSPACE_ROOT / "template" / "cover-letter.rules.md",
                    router=_ScriptedWaveRouter(mode="all_out"),
                )

    def test_pipeline_mode_profiles_auto_smart_and_auto_full_preserve_audit_truth(self) -> None:
        class _ModeProfileRouter:
            def __init__(self) -> None:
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
                is_unclear = "UnclearCo" in user_txt
                if role == "analyzer":
                    payload: dict[str, Any] = _valid_eligibility_payload()
                    if is_unclear:
                        payload = {
                            "eligibility_verdict": "UNCLEAR",
                            "disqualifier_quote": None,
                            "reason": "German fluency unclear.",
                            "requirements": [
                                {
                                    "requirement": "German B2",
                                    "kind": "must_have",
                                    "status": "missing_or_unclear",
                                    "fact_ids": [],
                                    "quote": "Deutsch B2 erforderlich",
                                }
                            ],
                        }
                    model = "minimaxai/minimax-m3.1-flash"
                elif role == "drafter":
                    payload = _valid_draft_payload()
                    if is_unclear:
                        payload["slots"]["company_name"] = "UnclearCo"
                        payload["missing_requirements"] = [
                            {"requirement": "German B2", "status": "missing_or_unclear"}
                        ]
                    else:
                        payload["slots"]["company_name"] = "CleanCo"
                    model = "mistralai/mistral-large-4-1t-a52b"
                else:
                    payload = {"passed": True, "violations": [], "summary": "Clean."}
                    model = "nvidia/nemotron-3.5-super-vl-120b-a12b"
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
                    usage={"prompt_tokens": 10, "completion_tokens": 10},
                    attempts=[],
                )
                return JsonCompletionResult(parsed=payload, violations=[], response=resp, retry_used=False)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            facts_path = tmp_dir / "facts.json"
            facts_list = _base_facts()
            facts_path.write_text(json.dumps({"facts_version": 1, "facts": facts_list}), encoding="utf-8")
            now_utc = datetime.now(timezone.utc)
            today = now_utc.date().isoformat()

            def _seed_and_run(name: str, pause_for_gmail: bool) -> tuple[dict[str, Any], Path]:
                settings_path = tmp_dir / f"settings_{name}.json"
                db_path = tmp_dir / f"ledger_{name}.sqlite"
                out_dir = tmp_dir / f"out_{name}"
                settings_obj = _base_settings()
                settings_obj["mode"] = "auto"
                settings_obj["approval"] = {"pauseForGmail": pause_for_gmail}
                settings_path.write_text(json.dumps(settings_obj), encoding="utf-8")
                _, rank_fp = build_profile_query(facts_list, settings_obj, facts_version=1)
                conn = connect(db_path=db_path)
                try:
                    init_schema(conn)
                    with conn:
                        for jid, comp, score in ((1, "CleanCo", 1.2), (2, "UnclearCo", 1.1)):
                            conn.execute(
                                """
                                INSERT INTO jobs (apply_url_key, apply_url, title_key, company, title, description, posted_at, posted_day, first_seen_at, origin)
                                VALUES (?, ?, ?, ?, 'Working Student Python', 'We are hiring working students with Python and FastAPI backend engineering experience in Berlin.', ?, ?, ?, 'arbeitnow')
                                """,
                                (f"{name}-u{jid}", f"https://ex.com/{name}/{jid}", f"{name}-t{jid}", comp, today, today, now_utc.isoformat()),
                            )
                            conn.execute(
                                """
                                INSERT INTO rank_state (job_id, score, tier, ranked_at, rank_fingerprint, first_seen_at)
                                VALUES (?, ?, 'A', ?, ?, ?)
                                """,
                                (jid, score, now_utc.isoformat(), rank_fp, now_utc.isoformat()),
                            )
                finally:
                    conn.close()

                res = run_pipeline(
                    mode=None,
                    db_path=db_path,
                    backup_path=None,
                    out_dir=out_dir,
                    settings_path=settings_path,
                    facts_path=facts_path,
                    models_path=WORKSPACE_ROOT / "config" / "models.yaml",
                    template_md_path=WORKSPACE_ROOT / "template" / "cover-letter.template.md",
                    template_docx_path=WORKSPACE_ROOT / "template" / "cover_letter_template.docx",
                    rules_md_path=WORKSPACE_ROOT / "template" / "cover-letter.rules.md",
                    router=_ModeProfileRouter(),
                )
                return res, out_dir

            res_smart, _ = _seed_and_run("smart", pause_for_gmail=True)
            self.assertEqual(res_smart["mode"], "auto")
            self.assertTrue(res_smart["pause_for_gmail"])
            smart_by_comp = {b["company"]: b for b in res_smart["exported_bundles"]}
            self.assertFalse(smart_by_comp["CleanCo"]["approval_required"])
            self.assertEqual(smart_by_comp["CleanCo"]["status"], "auto_ready")
            self.assertTrue(smart_by_comp["UnclearCo"]["approval_required"])
            self.assertEqual(smart_by_comp["UnclearCo"]["status"], "pending_approval")

            res_full, _ = _seed_and_run("full", pause_for_gmail=False)
            self.assertEqual(res_full["mode"], "auto")
            self.assertFalse(res_full["pause_for_gmail"])
            full_by_comp = {b["company"]: b for b in res_full["exported_bundles"]}
            self.assertFalse(full_by_comp["CleanCo"]["approval_required"])
            self.assertEqual(full_by_comp["CleanCo"]["status"], "auto_ready")
            self.assertFalse(full_by_comp["UnclearCo"]["approval_required"])
            self.assertTrue(full_by_comp["UnclearCo"]["review_recommended"])
            self.assertEqual(full_by_comp["UnclearCo"]["status"], "auto_ready")

            check_report = json.loads(
                (Path(full_by_comp["UnclearCo"]["bundle_dir"]) / "check_report.json").read_text(encoding="utf-8")
            )
            self.assertTrue(check_report["approval_required"])


if __name__ == "__main__":
    unittest.main()
