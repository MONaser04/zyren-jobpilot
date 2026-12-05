"""Regression tests covering all 5 root-cause fixes across Pillars 1-5."""

from __future__ import annotations

import ast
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

from check_letter import (  # noqa: E402
    MAX_ESTIMATED_LINES,
    _extract_numeric_tokens,
    load_template_spec,
    validate_draft,
)
from common.filters import FILTER_VERSION, evaluate_hard_filters  # noqa: E402
from common.ledger import connect, init_schema, resolve_stage6_policy  # noqa: E402
from common.models import ModelRouter, load_models_config  # noqa: E402
from critic_letter import build_critic_messages, critique_and_repair  # noqa: E402
from dashboard_stats import collect_dashboard_stats, render_dashboard_html  # noqa: E402
from draft_letter import DraftLetterResult, draft_cover_letter  # noqa: E402
from eligibility import analyze_job_eligibility  # noqa: E402
from ingest_jobs import _reconcile_stage0_filter_changes, compute_filter_fingerprint  # noqa: E402
from run_pipeline import _parse_args, _read_active_stage_run_id, run_pipeline_stage  # noqa: E402
from score_jobs import apply_stage4_tiering  # noqa: E402


class _NoopLimiter:
    def acquire(self, conn: sqlite3.Connection) -> None:
        _ = conn

    def record_call(self, conn: sqlite3.Connection, bucket: str) -> None:
        _ = conn, bucket

    @staticmethod
    def backoff_delay(attempt: int) -> float:
        _ = attempt
        return 0.01


def _sample_facts() -> list[dict[str, Any]]:
    return [
        {
            "id": "FACT-1",
            "category": "education",
            "text": "Studium: B.Sc. Computer Science (Start: Wintersemester 2026/2027), Example University",
            "confirmed": True,
        },
        {
            "id": "FACT-3",
            "category": "language",
            "text": "Aktueller Deutschkurs: Vorbereitender Intensiv-Deutschkurs an der Technical Academy (04.2026–09.2026)",
            "confirmed": True,
        },
        {
            "id": "FACT-4",
            "category": "status",
            "text": "Status: Immatrikulierter Student (Wintersemester 2026/2027)",
            "confirmed": True,
        },
        {
            "id": "FACT-7",
            "category": "education",
            "text": "B.A. Applied Humanities, Example State University (10.2021–06.2025), Grade: 91.17% - GPA: 3.85 (A)",
            "confirmed": True,
        },
        {
            "id": "FACT-12",
            "category": "experience",
            "text": "AI Systems Engineer & Tool Developer (Example Systems, seit 02.2026): C++20, Python, Git, CI/CD, AI Evaluation",
            "confirmed": True,
        },
        {
            "id": "FACT-32",
            "category": "skill",
            "text": "Programmiersprache: Python",
            "confirmed": True,
        },
        {
            "id": "FACT-51",
            "category": "language",
            "text": "Deutschkenntnisse: Zertifikat B2 (bestanden), Englisch C1",
            "confirmed": True,
        },
    ]


def _base_settings() -> dict[str, Any]:
    return {
        "mode": "auto",
        "approval": {"pauseForGmail": True},
        "candidate": {
            "languages": {"german": "B2", "english": "C1"},
            "allowedWorkHoursPerWeek": 20,
            "allowedLocations": ["Berlin", "Remote DE"],
        },
        "stage6": {"tiers": ["A", "B"], "allowUnclear": False},
    }


def _make_clean_en_draft() -> dict[str, Any]:
    return {
        "language": "en",
        "slots": {
            "company_name": "TestCorp GmbH",
            "department_name": "AI Engineering",
            "contact_person": "Hiring Team",
            "company_street": "Musterstr. 1",
            "postal_code": "10115",
            "city": "Berlin",
            "current_date": "14.11.2026",
            "job_title": "Working Student AI Systems",
            "reference_and_source_line": "Job Portal",
            "salutation": "Dear Hiring Team,",
            "opening_hook": (
                "I apply for the Working Student AI Systems position with hands-on "
                "Python and C++20 experience at Example Systems since February 2026 [FACT-12]."
            ),
            "academic_skill_bridge": (
                "I am enrolled for Wintersemester 2026/2027 B.Sc. Computer Science at Example University [FACT-1] [FACT-4]. "
                "Previously, I completed B.A. Applied Humanities at Example State University with 91.17% and GPA 3.85 [FACT-7]."
            ),
            "practical_experience_paragraph": (
                "At Example Systems since February 2026, I developed Python, C++20, Git, CI/CD, "
                "and AI Evaluation tooling [FACT-12] [FACT-32]."
            ),
            "company_fit_value_paragraph": (
                "My Python programming, CI/CD, and AI Evaluation background aligns with "
                "Working Student AI Systems at TestCorp GmbH [FACT-12] [FACT-32]."
            ),
            "closing_availability_and_cta": "I am glad to clarify details in an interview.",
        },
        "missing_requirements": [],
    }


class PipelineRootFixesTests(unittest.TestCase):
    """Verify Pillars 1-5 root-cause fixes end-to-end."""

    def setUp(self) -> None:
        self._prev_api_key = os.environ.get("NVIDIA_API_KEY")
        os.environ["NVIDIA_API_KEY"] = "nvapi-root-fix-test-key"

    def tearDown(self) -> None:
        if self._prev_api_key is None:
            os.environ.pop("NVIDIA_API_KEY", None)
        else:
            os.environ["NVIDIA_API_KEY"] = self._prev_api_key

    @staticmethod
    def _mem_conn() -> sqlite3.Connection:
        conn = sqlite3.connect(":memory:")
        conn.row_factory = sqlite3.Row
        init_schema(conn)
        return conn

    def test_models_yaml_and_reasoning_budget_400_stepdown(self) -> None:
        cfg = load_models_config(WORKSPACE_ROOT / "config" / "models.yaml")
        self.assertNotIn("stepfun-ai/step-5-preview", cfg.specs)
        self.assertEqual(cfg.specs[cfg.critic_id].reasoning_mode, "budget")
        self.assertEqual(cfg.specs[cfg.critic_id].reasoning_budget, 1200)

        seen_payloads: list[dict[str, Any]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            seen_payloads.append(body)
            if "reasoning_budget" in body:
                return httpx.Response(400, text="reasoning_budget unsupported on endpoint")
            return httpx.Response(
                200,
                json={"choices": [{"finish_reason": "stop", "message": {"content": '{"passed": true}'}}]},
            )

        router = ModelRouter(
            cfg,
            limiter=_NoopLimiter(),
            transport=httpx.MockTransport(handler),
            sleep_fn=lambda _s: None,
        )
        conn = self._mem_conn()
        try:
            resp = router.invoke_role(
                conn,
                "critic",
                [{"role": "user", "content": "audit"}],
                pinned_model=cfg.critic_id,
                allow_fallback=False,
            )
            self.assertIn("passed", resp.content)
            self.assertGreaterEqual(len(seen_payloads), 2)
            self.assertEqual(seen_payloads[0].get("reasoning_budget"), 1200)
            self.assertNotIn("reasoning_budget", seen_payloads[-1])
        finally:
            conn.close()

    def test_stage0_v2_filters_and_reconcile(self) -> None:
        self.assertEqual(FILTER_VERSION, "stage0:v3")
        strict_settings = {
            **_base_settings(),
            "filters": {
                "employment": {"excludeFulltimeUnlessStudentOrPartTime": True},
                "studentStatus": {"excludeCompletedCsStemDegree": True},
                "languageCeiling": {
                    "enabled": True,
                    "maxCefr": "B2",
                    "checkedLanguages": ["deutsch", "german"],
                },
                "location": {
                    "allowAnyOnsite": False,
                    "onsiteHybridAllowedCities": ["berlin", "potsdam"],
                    "allowAnyRemote": False,
                    "remoteAllowedCountries": ["germany", "deutschland"],
                },
            },
        }

        # 1) Verhandlungssicheres Deutsch -> C1/C2 equivalent rejection.
        r_lang = evaluate_hard_filters(
            {
                "title": "Werkstudent Python (m/w/d)",
                "description": "Du bringst verhandlungssichere Deutschkenntnisse sowie Python mit. 100% Remote Deutschland.",
            },
            settings=strict_settings,
        )
        self.assertFalse(r_lang.passed)
        self.assertIn("excluded_language_above_max_cefr", r_lang.exclusion_reasons)

        # 2) 100% Remote DE + optional annual event vor Ort -> MUST pass!
        r_remote = evaluate_hard_filters(
            {
                "title": "Working Student Python Backend (m/w/d)",
                "description": "100% Remote in Deutschland (Homeoffice). Einmal jährlich optionales Team-Event vor Ort in Munich. Gute Englischkenntnisse.",
            },
            settings=strict_settings,
        )
        self.assertTrue(r_remote.passed, msg=f"Unexpected exclusions: {r_remote.exclusion_reasons}")
        self.assertEqual(r_remote.location_mode, "remote_allowed")

        # 3) Non-allowed city header + hybrid/homeoffice möglich -> MUST reject!
        r_munich = evaluate_hard_filters(
            {
                "title": "Werkstudent Informatik (m/w/d) - Standort Munich",
                "description": "Arbeitsort: Munich (Hybrid, Homeoffice möglich). Gute Python-Kenntnisse.",
            },
            settings=strict_settings,
        )
        self.assertFalse(r_munich.passed)
        self.assertIn("excluded_location_outside_allowed", r_munich.exclusion_reasons)

        # 4) _reconcile_stage0_filter_changes restores falsely blocked remote DE job & excludes newly caught job.
        conn = self._mem_conn()
        try:
            now_iso = datetime.now(timezone.utc).isoformat()
            with conn:
                conn.execute(
                    """
                    INSERT INTO jobs (id, apply_url_key, apply_url, title_key, company, title, description, first_seen_at, origin)
                    VALUES (1, 'k1', 'https://ex.com/1', 'tk1', 'RemoteCo', 'Werkstudent Python',
                            '100% Remote Deutschland. Einmal im Jahr optionales Team-Event vor Ort in Munich.', ?, 'arbeitnow'),
                           (2, 'k2', 'https://ex.com/2', 'tk2', 'LangCo', 'Werkstudent Data',
                            'Verhandlungssichere Deutschkenntnisse erforderlich. 100% Remote Deutschland.', ?, 'arbeitnow')
                    """,
                    (now_iso, now_iso),
                )
                conn.execute(
                    """
                    INSERT INTO eligibility (job_id, verdict, quote, fingerprint, updated_at)
                    VALUES (1, 'INELIGIBLE', 'vor Ort', 'stage0:oldfp', ?)
                    """,
                    (now_iso,),
                )
            fp = compute_filter_fingerprint(strict_settings)
            stats = _reconcile_stage0_filter_changes(conn, fp, settings=strict_settings, now_iso=now_iso)
            self.assertEqual(stats["restored"], 1)
            self.assertEqual(stats["newly_excluded"], 1)
            self.assertIsNone(conn.execute("SELECT 1 FROM eligibility WHERE job_id = 1").fetchone())
            row2 = conn.execute("SELECT verdict, fingerprint FROM eligibility WHERE job_id = 2").fetchone()
            self.assertEqual(row2["verdict"], "INELIGIBLE")
            self.assertTrue(str(row2["fingerprint"]).startswith("stage0:"))
        finally:
            conn.close()

    def test_stage5_negation_trap_respects_sentence_boundaries(self) -> None:
        cfg = load_models_config(WORKSPACE_ROOT / "config" / "models.yaml")

        def ok_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            user_txt = body["messages"][-1]["content"]
            if "Anforderungen: C1 Deutsch" in user_txt:
                payload = {
                    "eligibility_verdict": "INELIGIBLE",
                    "disqualifier_quote": "C1 Deutsch erforderlich",
                    "reason": "C1 Deutsch required while candidate has B1.",
                    "requirements": [
                        {
                            "requirement": "C1 Deutsch erforderlich",
                            "kind": "must_have",
                            "status": "gap",
                            "fact_ids": ["FACT-51"],
                            "quote": "C1 Deutsch erforderlich",
                        }
                    ],
                }
            else:
                payload = {
                    "eligibility_verdict": "INELIGIBLE",
                    "disqualifier_quote": "Programmierkenntnisse erforderlich",
                    "reason": "Claims missing skills.",
                    "requirements": [
                        {
                            "requirement": "Programmierkenntnisse",
                            "kind": "must_have",
                            "status": "gap",
                            "fact_ids": [],
                            "quote": "Programmierkenntnisse erforderlich",
                        }
                    ],
                }
            return httpx.Response(
                200,
                json={"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(payload)}}]},
            )

        router = ModelRouter(
            cfg,
            limiter=_NoopLimiter(),
            transport=httpx.MockTransport(ok_handler),
            sleep_fn=lambda _s: None,
        )
        conn = self._mem_conn()
        try:
            # Real disqualifier adjacent to an unrelated "Keine Überstunden." sentence MUST stay INELIGIBLE.
            job_real = {
                "id": 101,
                "company": "StrictGmbH",
                "title": "Werkstudent Backend",
                "description": "Anforderungen: C1 Deutsch erforderlich. Keine Überstunden nötig.",
                "apply_url": "https://ex.com/101",
            }
            res_real = analyze_job_eligibility(
                conn,
                job_real,
                router=router,
                settings=_base_settings(),
                confirmed_facts=_sample_facts(),
                facts_version=1,
                persist=False,
                record_ai_pass=False,
            )
            self.assertEqual(res_real.verdict, "INELIGIBLE")

            # Negated requirement inside the same clause MUST still downgrade to UNCLEAR.
            job_trap = {
                "id": 102,
                "company": "FlexGmbH",
                "title": "Werkstudent Support",
                "description": "Keine Programmierkenntnisse erforderlich für den Einstieg.",
                "apply_url": "https://ex.com/102",
            }
            res_trap = analyze_job_eligibility(
                conn,
                job_trap,
                router=router,
                settings=_base_settings(),
                confirmed_facts=_sample_facts(),
                facts_version=1,
                persist=False,
                record_ai_pass=False,
            )
            self.assertEqual(res_trap.verdict, "UNCLEAR")
        finally:
            conn.close()

    def test_stage4_track_gate_and_compressed_logits(self) -> None:
        batch = [
            {"job_id": 1, "title": "Werkstudent AI & Python", "skills": "Python, LLM", "description_head": "KI-Evaluierung", "raw_score": -2.6, "priority_tier": 2},
            {"job_id": 2, "title": "Werkstudent Brand Design & Social Content", "skills": "Figma", "description_head": "Social Media Campaigns", "raw_score": -2.4, "priority_tier": 1},
            {"job_id": 3, "title": "Werkstudent Redaktion Zeitgeschichte", "skills": "", "description_head": "Journalismus", "raw_score": -2.45, "priority_tier": 1},
            {"job_id": 4, "title": "Reinigungskraft Teilzeit", "skills": "", "description_head": "Gebäudereinigung", "raw_score": -2.35, "priority_tier": 1},
        ]
        tiered = apply_stage4_tiering(
            batch,
            enforce_track_gate=True,
            primary_track_keywords=["Python", "AI", "LLM"],
            off_track_keywords=["Brand Design", "Social Content", "Redaktion", "Reinigungskraft", "Talent Pool"],
        )
        by_id = {x["job_id"]: x for x in tiered}
        self.assertEqual(by_id[1]["tier"], "A")
        self.assertEqual(by_id[2]["tier"], "C")
        self.assertEqual(by_id[3]["tier"], "C")
        self.assertEqual(by_id[4]["tier"], "C")

        # Single-item off-track fallback (span == 0) must still cap at C with rel_norm == 0.0.
        single_off = apply_stage4_tiering(
            [{"job_id": 9, "title": "Talent Pool (m/w/d)", "skills": "", "description_head": "", "raw_score": -2.5, "priority_tier": 1}],
            enforce_track_gate=True,
            primary_track_keywords=["Python", "AI", "LLM"],
            off_track_keywords=["Brand Design", "Social Content", "Redaktion", "Reinigungskraft", "Talent Pool"],
        )
        self.assertEqual(single_off[0]["tier"], "C")
        self.assertEqual(single_off[0]["rel_norm"], 0.0)

    def test_gate1_language_dates_compounds_49_lines_and_auto_condense(self) -> None:
        self.assertEqual(MAX_ESTIMATED_LINES, 49)

        # Date & academic span token extraction
        toks = _extract_numeric_tokens("Seit 02.2026 im Wintersemester 2026/2027, Februar 2026")
        self.assertTrue({"2026", "02", "2", "2027", "02.2026"}.issubset(toks))

        spec = load_template_spec(WORKSPACE_ROOT / "template" / "cover-letter.template.md")
        facts_map = {f["id"]: f for f in _sample_facts()}
        draft = _make_clean_en_draft()
        res = validate_draft(draft, facts_by_id=facts_map, template_spec=spec)
        self.assertTrue(res["passed"], msg=f"Unexpected Gate 1 violations: {res['violations']}")
        self.assertEqual(res["metrics"]["lang"], "en")

        # 48-line draft must pass; fabricated ungrounded claim must still fail.
        bad = _make_clean_en_draft()
        bad["slots"]["practical_experience_paragraph"] = (
            "I managed Kubernetes production clusters for 10 years at Hyperscale Corp [FACT-12]."
        )
        bad_res = validate_draft(bad, facts_by_id=facts_map, template_spec=spec)
        self.assertFalse(bad_res["passed"])

        # draft_cover_letter auto-condense pass recovers overlong draft without injecting [[Check this]].
        too_long = _make_clean_en_draft()
        too_long["slots"]["company_fit_value_paragraph"] = (
            "My Python programming, CI/CD, C++20, and AI Evaluation experience from Example Systems " * 4
        ).strip() + " [FACT-12] [FACT-32]."
        # Repair returns slightly > 1950 total chars or >49 lines? Exceed slot cap/total chars triggers repair,
        # and if repair hits exceeds_one_page only, condense_prompt triggers.
        overlong_49 = _make_clean_en_draft()
        overlong_49["slots"]["opening_hook"] = ("I build Python and C++20 tools at Example Systems since 02.2026 " * 4)[:215] + " [FACT-12]."
        overlong_49["slots"]["academic_skill_bridge"] = ("Enrolled in B.Sc. Computer Science at Example University with B.A. 91.17% " * 3)[:235] + " [FACT-1] [FACT-7]."
        overlong_49["slots"]["practical_experience_paragraph"] = ("At Example Systems since February 2026 using Python C++20 Git CI/CD AI Evaluation " * 5)[:440] + " [FACT-12] [FACT-32]."
        overlong_49["slots"]["company_fit_value_paragraph"] = ("Strong alignment with Python C++20 CI/CD and AI Evaluation at TestCorp GmbH " * 5)[:375] + " [FACT-12] [FACT-32]."
        overlong_49["slots"]["closing_availability_and_cta"] = ("Available 20h per week alongside Example University and Technical Academy course " * 2)[:195] + " [FACT-3]."

        calls: list[str] = []

        def draft_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            last_msg = body["messages"][-1]["content"]
            calls.append(last_msg[:60])
            if "condense" in last_msg.lower() or "over the 1-page A4 limit" in last_msg:
                return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(_make_clean_en_draft())}}]})
            if "FAILED Gate 1 deterministic checks" in last_msg:
                return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(overlong_49)}}]})
            return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(too_long)}}]})

        router = ModelRouter(
            load_models_config(WORKSPACE_ROOT / "config" / "models.yaml"),
            limiter=_NoopLimiter(),
            transport=httpx.MockTransport(draft_handler),
            sleep_fn=lambda _s: None,
        )
        conn = self._mem_conn()
        try:
            dres = draft_cover_letter(
                conn,
                {"id": 50, "company": "TestCorp GmbH", "title": "Working Student AI Systems", "description": "Python AI role"},
                router=router,
                settings=_base_settings(),
                confirmed_facts=_sample_facts(),
                template_md_path=WORKSPACE_ROOT / "template" / "cover-letter.template.md",
                rules_md_path=WORKSPACE_ROOT / "template" / "cover-letter.rules.md",
                models_path=WORKSPACE_ROOT / "config" / "models.yaml",
                persist=False,
            )
            self.assertTrue(dres.gate1_passed, msg=f"Expected condense recovery, got violations={dres.gate1.get('violations')}")
            self.assertFalse(dres.slots["opening_hook"].startswith("[[Check this]]"))
        finally:
            conn.close()

    def test_gate2_critic_sees_all_facts_locked_anchors_and_no_hook_corruption(self) -> None:
        spec = load_template_spec(WORKSPACE_ROOT / "template" / "cover-letter.template.md")
        facts_map = {f["id"]: f for f in _sample_facts()}
        draft_data = _make_clean_en_draft()
        draft_obj = DraftLetterResult(
            job_id=77,
            language="en",
            posting_requests_salary=False,
            slots=draft_data["slots"],
            cited_fact_ids=["FACT-1", "FACT-4", "FACT-7", "FACT-12", "FACT-32"],
            gaps=[],
            gate1={"passed": True, "violation_count": 0, "violations": [], "metrics": {}},
            gate1_passed=True,
            export_blocked=False,
            flag=None,
            repair_retry_used=False,
            json_retry_used=False,
            model_used="mistralai/mistral-large-4-1t-a52b",
            primary_model="mistralai/mistral-large-4-1t-a52b",
            fallback_used=False,
            same_family_degraded=False,
            approval_required=True,
            attempts=[],
            usage={},
        )
        messages, det_viols = build_critic_messages(
            "Working Student AI Systems in Berlin",
            draft_obj,
            facts_map,
            spec,
            WORKSPACE_ROOT.joinpath("template", "cover-letter.rules.md").read_text(encoding="utf-8"),
        )
        self.assertEqual(det_viols, [])
        user_msg = messages[-1]["content"]
        self.assertIn("FACT-3", user_msg)
        self.assertIn("FACT-51", user_msg)
        self.assertIn("Read-only locked template anchors", user_msg)
        self.assertIn("Dynamic draft slots & metadata to audit", user_msg)

        # If repair after Gate 2 fails Gate 1, opening_hook must NOT get "[[Check this]] " prefixed,
        # and audit.violations must contain ONLY Gate 1 failures (not stale initial critic essays).
        def fail_handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            if "GATE 2 AUDIT REQUEST" in body["messages"][-1]["content"]:
                audit_payload = {
                    "passed": False,
                    "violations": [
                        {
                            "category": "tone_or_rule_violation",
                            "slot": "opening_hook",
                            "quote": "Python",
                            "cited_fact_ids": ["FACT-12"],
                            "explanation": "Initial critic nitpick.",
                            "repair_instruction": "Rephrase slightly.",
                        }
                    ],
                    "summary": "Initial critic nitpick.",
                }
                return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(audit_payload)}}]})
            # Drafter repair accidentally returns uncited sentence -> Gate 1 fails
            broken_repair = _make_clean_en_draft()
            broken_repair["slots"]["opening_hook"] = "I want this job without any citation."
            return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(broken_repair)}}]})

        router = ModelRouter(
            load_models_config(WORKSPACE_ROOT / "config" / "models.yaml"),
            limiter=_NoopLimiter(),
            transport=httpx.MockTransport(fail_handler),
            sleep_fn=lambda _s: None,
        )
        conn = self._mem_conn()
        try:
            res = critique_and_repair(
                conn,
                {"id": 77, "company": "TestCorp GmbH", "title": "Working Student AI Systems", "description": "Python AI role"},
                draft_obj,
                router=router,
                settings=_base_settings(),
                confirmed_facts=_sample_facts(),
                facts_by_id=facts_map,
                template_spec=spec,
                persist=False,
            )
            self.assertFalse(res.passed)
            self.assertTrue(res.export_blocked)
            self.assertFalse(res.draft.slots["opening_hook"].startswith("[[Check this]]"))
            expls = [str(v.get("explanation") or "") for v in res.audit.violations]
            self.assertFalse(any("Initial critic nitpick" in e for e in expls))
            self.assertTrue(any("citation" in e.lower() for e in expls))
        finally:
            conn.close()

    def test_stage6_policy_and_human_readable_dashboard_reasons(self) -> None:
        self.assertEqual(
            resolve_stage6_policy({"stage6": {"tiers": ["A", "B"], "allowUnclear": False}}),
            (("A", "B"), False),
        )
        self.assertEqual(resolve_stage6_policy({}), (("A", "B", "C"), True))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "ledger.sqlite"
            settings_path = root / "settings.json"
            out_dir = root / "out"
            settings_path.write_text(json.dumps(_base_settings()), encoding="utf-8")
            now_iso = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
            conn = connect(db_path)
            init_schema(conn)
            try:
                with conn:
                    # Job 1: Tier A, UNCLEAR -> excluded from stage6_pending_export because allowUnclear=False
                    # Job 2: Tier C, ELIGIBLE -> excluded because tiers=['A', 'B']
                    # Job 3: Tier A, ELIGIBLE, blocked with verbose Gate 1 + Gate 2 technical messages
                    for jid in (1, 2, 3):
                        conn.execute(
                            """
                            INSERT INTO jobs (id, apply_url_key, apply_url, title_key, company, title, description, posted_day, first_seen_at, origin)
                            VALUES (?, ?, ?, ?, ?, 'Werkstudent KI', 'desc', ?, ?, 'arbeitnow')
                            """,
                            (jid, f"k-{jid}", f"https://ex.com/{jid}", f"tk-{jid}", f"Co{jid}", now_iso[:10], now_iso),
                        )
                    conn.execute(
                        "INSERT INTO rank_state (job_id, rank_fingerprint, score, tier, chunk_count, ranked_at, first_seen_at) VALUES (1, 'fp', 0.9, 'A', 1, ?, ?), (2, 'fp', 0.4, 'C', 1, ?, ?), (3, 'fp', 0.9, 'A', 1, ?, ?)",
                        (now_iso, now_iso, now_iso, now_iso, now_iso, now_iso),
                    )
                    conn.execute(
                        "INSERT INTO eligibility (job_id, verdict, requirements_json, fingerprint, updated_at) VALUES (1, 'UNCLEAR', '{}', 'ai:1', ?), (2, 'ELIGIBLE', '{}', 'ai:2', ?), (3, 'ELIGIBLE', '{}', 'ai:3', ?)",
                        (now_iso, now_iso, now_iso),
                    )
                    conn.execute(
                        "INSERT INTO outputs (job_id, kind, status, included, path, body, created_at) VALUES (3, 'letter', 'blocked', 0, '/tmp/3.json', ?, ?)",
                        (
                            json.dumps(
                                {
                                    "gate1": {
                                        "passed": False,
                                        "violations": [
                                            {"message": "Estimated rendered lines 48 exceeds 1-page cap 47"}
                                        ],
                                    },
                                    "gate2": {
                                        "passed": False,
                                        "violations": [
                                            {"explanation": "Draft failed Gate 1 or was already marked export_blocked prior to Gate 2."}
                                        ],
                                    },
                                }
                            ),
                            now_iso,
                        ),
                    )
            finally:
                conn.close()

            stats = collect_dashboard_stats(
                db_path=db_path, settings_path=settings_path, out_dir=out_dir, use_cache=False
            )
            self.assertEqual(stats["overview"]["stage6_pending_export"], 0)
            app3 = stats["applications"][0]
            self.assertEqual(app3["status_reason"], "Letter exceeds 1-page A4 limit (48 / 47 lines)")
            self.assertIn("Estimated rendered lines 48 exceeds", app3["status_reason_detail"])
            html_out = render_dashboard_html(stats)
            self.assertIn("Letter exceeds 1-page A4 limit (48 / 47 lines)", html_out)
            self.assertNotRegex(html_out, r"[\u0600-\u06FF]")


class StagedPipelineOrchestrationTests(unittest.TestCase):
    """Verify multi-stage n8n execution (Stage 0 -> Stage 6), state handoff, and workflow JSON."""

    @staticmethod
    def _write_test_configs(root: Path, *, mode: str = "approval") -> tuple[Path, Path]:
        settings_path = root / "settings.json"
        facts_path = root / "facts.json"
        settings = _base_settings()
        settings["mode"] = mode
        settings_path.write_text(json.dumps(settings), encoding="utf-8")
        facts_path.write_text(
            json.dumps({"facts_version": 1, "facts": _sample_facts()}),
            encoding="utf-8",
        )
        return settings_path, facts_path

    def test_multistage_execution_shared_run_id_health_handoff_and_concurrency_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "ledger.sqlite"
            backup_path = root / "ledger.backup.sqlite"
            out_dir = root / "out"
            out_dir.mkdir(parents=True, exist_ok=True)
            settings_path, facts_path = self._write_test_configs(root, mode="approval")
            now_iso = datetime.now(timezone.utc).replace(microsecond=0).isoformat()
            models_path = WORKSPACE_ROOT / "config" / "models.yaml"
            template_md_path = WORKSPACE_ROOT / "template" / "cover-letter.template.md"
            template_docx_path = WORKSPACE_ROOT / "template" / "cover_letter_template.docx"
            rules_md_path = WORKSPACE_ROOT / "template" / "cover-letter.rules.md"

            def fake_ingest(**kwargs: Any) -> dict[str, Any]:
                c = connect(db_path=kwargs["db_path"])
                try:
                    init_schema(c)
                    with c:
                        c.execute(
                            """
                            INSERT INTO jobs (id, apply_url_key, apply_url, title_key, company, title, description, posted_day, first_seen_at, origin)
                            VALUES (1, 'k-stage-1', 'https://ex.com/s1', 'tk-stage-1', 'StageCorp GmbH', 'Werkstudent KI', 'Python role', ?, ?, 'arbeitnow')
                            """,
                            (now_iso[:10], now_iso),
                        )
                finally:
                    c.close()
                return {
                    "ok": True,
                    "boards_executed": 1,
                    "boards_skipped_cooldown": 0,
                    "boards": [{"source_id": "arbeitnow", "status": "ok", "executed": True}],
                    "discovery": {"executed": True},
                    "stats": {
                        "processed": 1,
                        "inserted_or_updated": 1,
                        "dedup_merged": 0,
                        "stale_posted_rejected": 0,
                        "expired_or_closed": 0,
                        "prefilter_passed": 1,
                        "prefilter_excluded": 0,
                    },
                }

            def fake_score(**_kwargs: Any) -> dict[str, Any]:
                return {
                    "candidate_jobs": 1,
                    "stage1_triggered": False,
                    "selected_count": 1,
                    "needing_rerank_count": 1,
                    "overflow_count": 0,
                    "needing_rerank_ids": [1],
                    "selected": [
                        {
                            "job_id": 1,
                            "company": "StageCorp GmbH",
                            "title": "Werkstudent KI",
                            "tier": "A",
                            "composite_score": 0.91,
                            "location_mode": "remote",
                        }
                    ],
                }

            def fake_rerank(**kwargs: Any) -> dict[str, Any]:
                c = connect(db_path=kwargs["db_path"])
                try:
                    with c:
                        c.execute(
                            "INSERT OR REPLACE INTO rank_state (job_id, rank_fingerprint, score, tier, chunk_count, ranked_at, first_seen_at) VALUES (1, 'fp1', 0.92, 'A', 1, ?, ?)",
                            (now_iso, now_iso),
                        )
                finally:
                    c.close()
                return {
                    "candidate_jobs": 1,
                    "reranked_count": 1,
                    "failed_count": 0,
                    "tier_counts": {"A": 1},
                    "results": [
                        {
                            "job_id": 1,
                            "company": "StageCorp GmbH",
                            "title": "Werkstudent KI",
                            "tier": "A",
                            "composite_score": 0.92,
                        }
                    ],
                }

            observed_tier_waves: list[tuple[str, ...]] = []

            def fake_elig(**kwargs: Any) -> dict[str, Any]:
                tiers = tuple(kwargs.get("tiers") or ())
                observed_tier_waves.append(tiers)
                router = kwargs["router"]
                router._record_congestion("stepfun-ai/step-5-preview", weight=10)
                if "A" not in tiers:
                    return {"processed_count": 0, "skipped_cached": 0, "failed_jobs": [], "results": []}
                c = connect(db_path=kwargs["db_path"])
                try:
                    with c:
                        c.execute(
                            "INSERT OR REPLACE INTO eligibility (job_id, verdict, requirements_json, fingerprint, updated_at) VALUES (1, 'ELIGIBLE', '{}', 'ai:1', ?)",
                            (now_iso,),
                        )
                finally:
                    c.close()
                return {
                    "processed_count": 1,
                    "skipped_cached": 0,
                    "failed_jobs": [],
                    "results": [
                        {
                            "job_id": 1,
                            "company": "StageCorp GmbH",
                            "title": "Werkstudent KI",
                            "verdict": "ELIGIBLE",
                            "tier": "A",
                            "reason": "Fits Python skills",
                        }
                    ],
                }

            stage6_saw_degraded: list[bool] = []

            def fake_stage6(**kwargs: Any) -> dict[str, Any]:
                stage6_saw_degraded.append(bool(kwargs["router"].is_degraded("stepfun-ai/step-5-preview")))
                tiers = tuple(kwargs.get("tiers") or ())
                if "A" not in tiers:
                    return {
                        "candidate_count": 0,
                        "attempted_count": 0,
                        "exported_bundles": [],
                        "blocked_jobs": [],
                        "failed_jobs": [],
                        "stopped_reason": None,
                        "upstream_unavailable": False,
                    }
                return {
                    "candidate_count": 1,
                    "attempted_count": 1,
                    "exported_bundles": [
                        {
                            "job_id": 1,
                            "company": "StageCorp GmbH",
                            "title": "Werkstudent KI",
                            "tier": "A",
                            "verdict": "ELIGIBLE",
                            "approval_required": True,
                            "bundle_dir": str(out_dir / "1"),
                        }
                    ],
                    "blocked_jobs": [],
                    "failed_jobs": [],
                    "stopped_reason": None,
                    "upstream_unavailable": False,
                }

            common_kw: dict[str, Any] = {
                "db_path": db_path,
                "backup_path": backup_path,
                "out_dir": out_dir,
                "settings_path": settings_path,
                "facts_path": facts_path,
                "models_path": models_path,
                "template_md_path": template_md_path,
                "template_docx_path": template_docx_path,
                "rules_md_path": rules_md_path,
            }

            with (
                patch("ingest_jobs.run_ingest_cycle", side_effect=fake_ingest),
                patch("score_jobs.score_candidates", side_effect=fake_score),
                patch("rerank_jobs.rerank_candidates", side_effect=fake_rerank),
                patch("eligibility.run_eligibility_batch", side_effect=fake_elig),
                patch("run_pipeline._execute_stage6_and_export", side_effect=fake_stage6),
            ):
                r0 = run_pipeline_stage(stage="ingest", **common_kw)
                self.assertTrue(r0["ok"])
                self.assertEqual(r0["stage"], "ingest")
                run_id = int(r0["run_id"])
                self.assertEqual(_read_active_stage_run_id(db_path), run_id)

                with self.assertRaises(RuntimeError):
                    run_pipeline_stage(stage="ingest", **common_kw)

                r12 = run_pipeline_stage(stage="score", run_id=run_id, **common_kw)
                self.assertEqual(r12["selected_count"], 1)
                self.assertEqual(r12["needing_rerank_count"], 1)

                r34 = run_pipeline_stage(stage="rerank", run_id=run_id, **common_kw)
                self.assertEqual(r34["reranked_count"], 1)
                self.assertEqual(r34["tier_counts"], {"A": 1})

                r5 = run_pipeline_stage(stage="eligibility", run_id=run_id, **common_kw)
                self.assertEqual(r5["verdict_counts"]["ELIGIBLE"], 1)
                self.assertEqual(len(r5["decisions_preview"]), 1)
                self.assertEqual(observed_tier_waves, [("A",), ("B",)])

                r6 = run_pipeline_stage(stage="export", run_id=run_id, **common_kw)
                self.assertTrue(r6["ok"])
                self.assertEqual(r6["run_id"], run_id)
                self.assertTrue(bool(r6["ended_at"]))
                self.assertEqual(len(r6["exported_bundles"]), 1)
                self.assertTrue(all(stage6_saw_degraded) and bool(stage6_saw_degraded))
                self.assertIsNone(_read_active_stage_run_id(db_path))

            c = connect(db_path=db_path)
            try:
                row = c.execute("SELECT ended_at, error FROM runs WHERE id = ?", (run_id,)).fetchone()
                self.assertIsNotNone(row)
                self.assertIsNotNone(row["ended_at"])
                self.assertIsNone(row["error"])
            finally:
                c.close()

    def test_multistage_fast_resume_and_error_closes_run_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_path = root / "ledger.sqlite"
            backup_path = root / "ledger.backup.sqlite"
            out_dir = root / "out"
            bundle_dir = out_dir / "55"
            bundle_dir.mkdir(parents=True, exist_ok=True)
            docx_path = bundle_dir / "cover_letter.docx"
            docx_path.write_bytes(b"PK-stub")
            settings_path, facts_path = self._write_test_configs(root, mode="approval")
            now_iso = datetime.now(timezone.utc).replace(microsecond=0).isoformat()

            c = connect(db_path=db_path)
            try:
                init_schema(c)
                with c:
                    c.execute(
                        "INSERT INTO jobs (id, apply_url_key, apply_url, title_key, company, title, description, posted_day, first_seen_at, origin) VALUES (55, 'k-55', 'https://ex.com/55', 'tk-55', 'ResumeCo', 'Werkstudent Dev', 'Python', ?, ?, 'arbeitnow')",
                        (now_iso[:10], now_iso),
                    )
                    c.execute(
                        "INSERT INTO rank_state (job_id, rank_fingerprint, score, tier, chunk_count, ranked_at, first_seen_at) VALUES (55, 'fp55', 0.9, 'A', 1, ?, ?)",
                        (now_iso, now_iso),
                    )
                    c.execute(
                        "INSERT INTO eligibility (job_id, verdict, requirements_json, fingerprint, updated_at) VALUES (55, 'ELIGIBLE', '{}', 'ai:55', ?)",
                        (now_iso,),
                    )
                    c.execute(
                        "INSERT INTO outputs (job_id, kind, status, included, path, created_at) VALUES (55, 'letter', 'pending_approval', 1, ?, ?)",
                        (str(docx_path), now_iso),
                    )
            finally:
                c.close()

            common_kw: dict[str, Any] = {
                "db_path": db_path,
                "backup_path": backup_path,
                "out_dir": out_dir,
                "settings_path": settings_path,
                "facts_path": facts_path,
                "models_path": WORKSPACE_ROOT / "config" / "models.yaml",
                "template_md_path": WORKSPACE_ROOT / "template" / "cover-letter.template.md",
                "template_docx_path": WORKSPACE_ROOT / "template" / "cover_letter_template.docx",
                "rules_md_path": WORKSPACE_ROOT / "template" / "cover-letter.rules.md",
            }

            cooldown_ingest = {
                "ok": True,
                "boards_executed": 0,
                "boards_skipped_cooldown": 1,
                "boards": [],
                "discovery": {"executed": False},
                "stats": {},
            }
            with (
                patch("ingest_jobs.run_ingest_cycle", return_value=cooldown_ingest),
                patch("score_jobs.score_candidates", side_effect=AssertionError("should skip on fast_resume")),
                patch("rerank_jobs.rerank_candidates", side_effect=AssertionError("should skip on fast_resume")),
                patch("eligibility.run_eligibility_batch", side_effect=AssertionError("should skip on fast_resume")),
                patch("run_pipeline._execute_stage6_and_export", side_effect=AssertionError("should skip on fast_resume")),
            ):
                r0 = run_pipeline_stage(stage="ingest", **common_kw)
                self.assertTrue(r0["fast_resume"])
                rid = int(r0["run_id"])
                r12 = run_pipeline_stage(stage="score", run_id=rid, **common_kw)
                self.assertEqual(r12["skipped_reason"], "fast_resume_pending_approvals")
                r34 = run_pipeline_stage(stage="rerank", run_id=rid, **common_kw)
                self.assertEqual(r34["skipped_reason"], "fast_resume_pending_approvals")
                r5 = run_pipeline_stage(stage="eligibility", run_id=rid, **common_kw)
                self.assertEqual(r5["skipped_reason"], "fast_resume_pending_approvals")
                r6 = run_pipeline_stage(stage="export", run_id=rid, **common_kw)
                self.assertTrue(r6["resumed_pending_only"])
                self.assertEqual(len(r6["exported_bundles"]), 1)
                self.assertEqual(int(r6["exported_bundles"][0]["job_id"]), 55)

            active_ingest = {**cooldown_ingest, "boards_executed": 1, "boards_skipped_cooldown": 0}
            with (
                patch("ingest_jobs.run_ingest_cycle", return_value=active_ingest),
                patch("score_jobs.score_candidates", return_value={"candidate_jobs": 1, "stage1_triggered": False, "selected_count": 1, "overflow_count": 0, "needing_rerank_ids": [55], "selected": [{"job_id": 55}]}),
                patch("rerank_jobs.rerank_candidates", side_effect=RuntimeError("boom-rerank")),
            ):
                r0_err = run_pipeline_stage(stage="ingest", force_ingest=True, **common_kw)
                err_id = int(r0_err["run_id"])
                run_pipeline_stage(stage="score", run_id=err_id, **common_kw)
                with self.assertRaises(RuntimeError):
                    run_pipeline_stage(stage="rerank", run_id=err_id, **common_kw)

            self.assertIsNone(_read_active_stage_run_id(db_path))
            c = connect(db_path=db_path)
            try:
                row = c.execute("SELECT ended_at, error FROM runs WHERE id = ?", (err_id,)).fetchone()
                self.assertIsNotNone(row)
                self.assertIsNotNone(row["ended_at"])
                self.assertIn("[rerank] RuntimeError: boom-rerank", str(row["error"] or ""))
            finally:
                c.close()

    def test_n8n_daily_workflow_stage_nodes_and_cli_flags(self) -> None:
        wf_path = WORKSPACE_ROOT / "workflows" / "daily_job_pipeline.json"
        wf = json.loads(wf_path.read_text(encoding="utf-8"))
        nodes = wf.get("nodes") or []
        names = [str(n.get("name")) for n in nodes]
        self.assertNotIn("Run JobPilot Pipeline", names)

        expected_stages = [
            "Stage 0 - Fetch & Prefilter",
            "Stage 1-2 - Score & Shortlist",
            "Stage 3-4 - Rerank & Tiers",
            "Stage 5 - AI Eligibility",
            "Stage 6 - Draft, Critic & Export",
        ]
        for stage_name in expected_stages:
            self.assertIn(stage_name, names)

        for n in nodes:
            if n.get("type") == "n8n-nodes-base.code":
                params = n.get("parameters") or {}
                if params.get("language") == "pythonNative":
                    py_code = str(params.get("pythonCode") or "")
                    self.assertTrue(py_code.strip(), f"Empty pythonCode in node {n.get('name')}")
                    ast.parse(py_code)

        conns = wf.get("connections") or {}

        def _next_nodes(src: str) -> list[str]:
            return [
                str(edge["node"])
                for branch in ((conns.get(src) or {}).get("main") or [])
                for edge in branch
            ]

        self.assertIn("Stage 0 - Fetch & Prefilter", _next_nodes("Daily 09:00 Schedule"))
        self.assertIn("Stage 0 - Fetch & Prefilter", _next_nodes("Manual Trigger"))
        for idx in range(len(expected_stages) - 1):
            self.assertEqual(_next_nodes(expected_stages[idx]), [expected_stages[idx + 1]])
        self.assertEqual(_next_nodes(expected_stages[-1]), ["Filter Approval Required"])

        args = _parse_args(["--stage", "eligibility", "--run-id", "42"])
        self.assertEqual(args.stage, "eligibility")
        self.assertEqual(args.run_id, 42)


if __name__ == "__main__":
    unittest.main()
