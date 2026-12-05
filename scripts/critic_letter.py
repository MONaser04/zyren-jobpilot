"""Stage 6 Gate 2 cross-family critic audit and single-pass targeted repair."""

from __future__ import annotations

import argparse
import json
import logging
import re
import sqlite3
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final, Sequence

if __package__:
    from .check_letter import (
        DEFAULT_FACTS_JSON,
        DEFAULT_TEMPLATE_MD,
        TemplateSpec,
        load_facts_map,
        load_template_spec,
        strip_fact_tags,
    )
    from .common.ledger import DEFAULT_BACKUP_PATH, DEFAULT_DB_PATH, backup_ledger, connect
    from .common.models import DEFAULT_MODELS_PATH, ModelRouter
    from .common.textnorm import normalize_text
    from .draft_letter import (
        DEFAULT_RULES_MD,
        DraftLetterResult,
        CHECK_THIS_FLAG,
        _persist_draft_output,
        extract_cited_fact_ids,
        repair_draft_with_feedback,
    )
    from .eligibility import build_full_posting_text, format_scrubbed_facts_block
    from .score_jobs import (
        DEFAULT_SETTINGS_PATH,
        load_confirmed_facts,
        load_settings,
        utc_now_iso,
    )
else:
    _SCRIPTS_DIR = Path(__file__).resolve().parent
    if str(_SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS_DIR))

    from check_letter import (
        DEFAULT_FACTS_JSON,
        DEFAULT_TEMPLATE_MD,
        TemplateSpec,
        load_facts_map,
        load_template_spec,
        strip_fact_tags,
    )
    from common.ledger import DEFAULT_BACKUP_PATH, DEFAULT_DB_PATH, backup_ledger, connect
    from common.models import DEFAULT_MODELS_PATH, ModelRouter
    from common.textnorm import normalize_text
    from draft_letter import (
        DEFAULT_RULES_MD,
        CHECK_THIS_FLAG,
        DraftLetterResult,
        _persist_draft_output,
        extract_cited_fact_ids,
        repair_draft_with_feedback,
    )
    from eligibility import build_full_posting_text, format_scrubbed_facts_block
    from score_jobs import (
        DEFAULT_SETTINGS_PATH,
        load_confirmed_facts,
        load_settings,
        utc_now_iso,
    )

logger = logging.getLogger(__name__)

_PLACEHOLDER_TOKEN_RE: Final[re.Pattern[str]] = re.compile(r"\{\{([a-zA-Z0-9_]+)\}\}")

CRITIC_SCHEMA: Final[dict[str, Any]] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "passed": {"type": "boolean"},
        "violations": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "category": {
                        "type": "string",
                        "enum": [
                            "unsupported_claim",
                            "exaggerated_claim",
                            "ai_cliche",
                            "banned_hedging",
                            "unrequested_salary",
                            "pii_leak",
                            "tone_or_rule_violation",
                        ],
                    },
                    "slot": {"type": "string"},
                    "quote": {"type": "string"},
                    "cited_fact_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "explanation": {"type": "string", "minLength": 1},
                    "repair_instruction": {"type": "string", "minLength": 1},
                },
                "required": [
                    "category",
                    "slot",
                    "quote",
                    "cited_fact_ids",
                    "explanation",
                    "repair_instruction",
                ],
            },
        },
        "summary": {"type": "string", "minLength": 1},
    },
    "required": ["passed", "violations", "summary"],
}


@dataclass(slots=True)
class CriticAuditResult:
    """Result of one Gate 2 critic evaluation pass."""

    passed: bool
    violations: list[dict[str, Any]]
    summary: str
    model_used: str
    critic_family: str
    drafter_model: str
    same_family_degraded: bool
    approval_required: bool
    json_retry_used: bool
    attempts: list[dict[str, Any]]
    usage: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class CritiqueWorkflowResult:
    """Combined Gate 2 audit + optional single repair pass + Gate 1/2 final verdict."""

    job_id: int | None
    draft: DraftLetterResult
    audit: CriticAuditResult
    initial_audit: CriticAuditResult | None
    passed: bool
    export_blocked: bool
    flag: str | None
    repair_retry_used: bool
    same_family_degraded: bool
    approval_required: bool
    included: int
    output_id: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "passed": self.passed,
            "export_blocked": self.export_blocked,
            "flag": self.flag,
            "repair_retry_used": self.repair_retry_used,
            "same_family_degraded": self.same_family_degraded,
            "approval_required": self.approval_required,
            "included": self.included,
            "output_id": self.output_id,
            "language": self.draft.language,
            "model_used": self.draft.model_used,
            "critic_model_used": self.audit.model_used,
            "cited_fact_ids": self.draft.cited_fact_ids,
            "gaps": self.draft.gaps,
            "gate1": self.draft.gate1,
            "gate2": self.audit.to_dict(),
            "slots": self.draft.slots,
        }


def render_draft_text(
    slots: dict[str, str],
    language: str,
    template_spec: TemplateSpec,
    *,
    strip_citations: bool = False,
) -> str:
    """Render all locked sections into a single document string for inspection."""
    layout = template_spec.layouts.get(language) or template_spec.layouts.get("de", {})
    rendered_sections: list[str] = []
    for sec in template_spec.section_order:
        raw_sec = layout.get(sec, "")
        if not raw_sec:
            continue

        def _sub(match: re.Match[str]) -> str:
            val = str(slots.get(match.group(1), ""))
            return strip_fact_tags(val) if strip_citations else val

        rendered = _PLACEHOLDER_TOKEN_RE.sub(_sub, raw_sec)
        rendered_sections.append(rendered)
    return "\n\n".join(rendered_sections)


def _resolve_critic_inputs(
    conn: sqlite3.Connection,
    *,
    settings: dict[str, Any] | None,
    facts_by_id: dict[str, dict[str, Any]] | None,
    template_spec: TemplateSpec | None,
    facts_path: Path,
    template_md_path: Path,
    rules_md_path: Path,
    settings_path: Path,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], TemplateSpec, str]:
    active_settings = settings if settings is not None else load_settings(settings_path)
    if facts_by_id is None:
        _, loaded_facts = load_confirmed_facts(conn, facts_path=facts_path)
        facts_map = {str(f["id"]): dict(f) for f in loaded_facts}
        if not facts_map and facts_path.exists():
            facts_map = {
                fid: val
                for fid, val in load_facts_map(facts_path).items()
                if val.get("confirmed")
            }
    else:
        facts_map = facts_by_id

    spec = template_spec or load_template_spec(template_md_path)
    rules_text = rules_md_path.read_text(encoding="utf-8") if rules_md_path.exists() else ""
    return active_settings, facts_map, spec, rules_text


def compute_family_consistency(
    draft: DraftLetterResult,
    router: ModelRouter,
    settings: dict[str, Any],
    *,
    prior_same_family: bool = False,
    prior_approval: bool = False,
) -> tuple[bool, bool]:
    """Enforce approval_required = True whenever drafter degraded to critic's family."""
    spec_used = router.config.specs.get(draft.model_used)
    same_family = bool(
        prior_same_family
        or draft.same_family_degraded
        or (spec_used is not None and spec_used.family == router.config.critic_family)
    )
    approval_required = bool(
        same_family
        or prior_approval
        or draft.approval_required
        or str(settings.get("mode", "approval")).lower() == "approval"
    )
    return same_family, approval_required


def build_critic_messages(
    posting_text: str,
    draft: DraftLetterResult,
    facts_map: dict[str, dict[str, Any]],
    template_spec: TemplateSpec,
    rules_text: str,
) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    """Construct strict Gate 2 cross-family audit messages with PII-scrubbed cited facts."""
    cited_ids = extract_cited_fact_ids(draft.slots) or list(draft.cited_fact_ids)
    cited_facts: list[dict[str, Any]] = []
    deterministic_viols: list[dict[str, Any]] = []

    for fid in cited_ids:
        entry = facts_map.get(fid)
        if entry is None:
            deterministic_viols.append(
                {
                    "category": "unsupported_claim",
                    "slot": "body",
                    "quote": f"[{fid}]",
                    "cited_fact_ids": [fid],
                    "explanation": f"Draft cites unknown fact ID [{fid}] not present in confirmed facts.",
                    "repair_instruction": f"Remove [{fid}] and rewrite using only confirmed [FACT-n] IDs.",
                }
            )
            continue
        if not entry.get("confirmed", False):
            deterministic_viols.append(
                {
                    "category": "unsupported_claim",
                    "slot": "body",
                    "quote": f"[{fid}]",
                    "cited_fact_ids": [fid],
                    "explanation": f"Draft cites unconfirmed fact [{fid}].",
                    "repair_instruction": f"Replace [{fid}] with confirmed [FACT-n] evidence only.",
                }
            )
            continue
        cited_facts.append(entry)

    all_confirmed_facts = [
        entry for entry in facts_map.values() if bool(entry.get("confirmed", False))
    ]
    scrubbed_all_facts_block = (
        format_scrubbed_facts_block(all_confirmed_facts)
        if all_confirmed_facts
        else "(No confirmed CV facts found.)"
    )
    scrubbed_cited_block = (
        format_scrubbed_facts_block(cited_facts)
        if cited_facts
        else "(No cited facts found.)"
    )
    layout = template_spec.layouts.get(draft.language) or template_spec.layouts.get("de") or {}
    locked_anchor_lines: list[str] = []
    for sec_name, block in layout.items():
        if "{{" not in block:
            locked_anchor_lines.append(f"- [{sec_name}] {normalize_text(block)}")
    locked_anchors_summary = "\n".join(locked_anchor_lines) or "(none)"

    dynamic_slots_json = json.dumps(
        {
            "language": draft.language,
            "metadata": {
                k: draft.slots.get(k, "")
                for k in (
                    "company_name",
                    "department_name",
                    "contact_person",
                    "company_street",
                    "postal_code",
                    "city",
                    "current_date",
                    "job_title",
                    "reference_and_source_line",
                    "salutation",
                )
            },
            "dynamic_body_slots": {
                k: draft.slots.get(k, "")
                for k in (
                    "opening_hook",
                    "academic_skill_bridge",
                    "practical_experience_paragraph",
                    "company_fit_value_paragraph",
                    "closing_availability_and_cta",
                )
            },
        },
        ensure_ascii=False,
        indent=2,
    )

    system_prompt = (
        "You are an independent Gate 2 factual & quality critic for job cover letters.\n"
        "Audit ONLY the candidate's `dynamic_body_slots` and `metadata` against the COMPLETE list of confirmed "
        "`facts.json` entries below, `cover-letter.rules.md`, and the job posting.\n"
        "Output ONLY a strict JSON object matching the schema.\n\n"
        "CANDIDATE CONTEXT & FAIRNESS RULES (READ CAREFULLY):\n"
        "- EVERY `[FACT-n]` entry in `ALL confirmed CV facts` below is 100% VERIFIED from this candidate's CV.\n"
        "- Facts from the candidate's CV (e.g., role title `[FACT-1]` plus project description `[FACT-2]`, "
        "or education `[FACT-3]` plus skills `[FACT-4]`) all belong to this candidate.\n"
        "- Standard honest cover-letter bridging connecting confirmed skills, education, or projects to target "
        "responsibilities (e.g., connecting verified skills to the role's requirements using exact `[FACT-n]` IDs) "
        "is VALID and MUST NOT be flagged as `unsupported_claim` merely because a CV bullet does not phrase the exact same verb as the job ad!\n\n"
        "ZERO-TOLERANCE FAILURE CRITERIA (flag ONLY real violations in `dynamic_body_slots`/`metadata`):\n"
        "1. `unsupported_claim` / `exaggerated_claim`: ANY fabricated skill, tool, language, completed degree, role title, "
        "employer, leadership title, duration, or numerical metric NOT present anywhere in `ALL confirmed CV facts` "
        "(e.g., claiming 'Team Lead', 'Senior', 'Kubernetes', '5 years experience', or '+40% efficiency' when absent from facts.json).\n"
        "2. `ai_cliche`: Overt AI clichés or empty buzzwords ('mit großem Interesse', 'hiermit bewerbe ich mich', "
        "'über den Tellerrand', 'Hands-on-Mentalität', 'dynamisches Team', 'Synergien nutzen', 'thrilled to apply', "
        "'excited to apply', 'passionate self-starter', 'fast-paced environment', 'leverage synergies', 'delve', 'spearheaded').\n"
        "3. `banned_hedging`: Subjunctive/hesitant German or English phrasing ('würde', 'würden', 'könnte', 'könnten', "
        "'hätte', 'hätten', 'möchte', 'möchten', 'dürfte', 'dürften', 'sollte', 'sollten', 'eventuell', 'vielleicht', "
        "'möglicherweise', 'ich hoffe', 'would like to', 'could potentially', 'might be able to', 'hopefully', 'I hope').\n"
        "4. `unrequested_salary`: ANY salary, hourly wage, or compensation expectation when `posting_requests_salary` is false.\n"
        "5. `pii_leak`: Candidate personal email, phone number, or home street address appearing inside dynamic body slots.\n"
        "6. `tone_or_rule_violation`: Wrong language (`de` vs `en`), unresolved template placeholders, unnatural repetition "
        "of fixed template anchors, or weak/hedged closing CTA.\n\n"
        "LOCKED READ-ONLY TEMPLATE ANCHORS (NEVER AUDIT OR FLAG THESE):\n"
        "- Do NOT audit or reject the fixed template elements (subject prefix, sign-off, attachments label, "
        "candidate header/signature block) — those are locked template boilerplate.\n"
        "- Safe fallback values when absent from the posting are ALWAYS valid: department_name='Recruiting', "
        "contact_person='Personalabteilung'/'Hiring Team', salutation='Sehr geehrte Damen und Herren,'/'Dear Hiring Team,', "
        "company_street='Online-Bewerbung'/'Online Application', postal_code='-', city='Remote' (or posting city), "
        "reference_and_source_line='Ihre Stellenausschreibung'/'Your job posting', and today's date.\n"
        "- Set `passed: true` and `violations: []` whenever `dynamic_body_slots` and `metadata` are truthful against `facts.json` without fabricated skills/metrics, clichés, hedging, or rule errors."
    )

    user_prompt = (
        f"Metadata:\n"
        f"- language: {draft.language}\n"
        f"- posting_requests_salary: {draft.posting_requests_salary}\n"
        f"- drafter_model: {draft.model_used}\n"
        f"- same_family_degraded: {draft.same_family_degraded}\n"
        f"- cited_fact_ids_in_slots: {', '.join(cited_ids) or '(none)'}\n\n"
        f"Template rules (`cover-letter.rules.md`):\n{rules_text}\n\n"
        f"Read-only locked template anchors (DO NOT flag):\n{locked_anchors_summary}\n\n"
        f"ALL confirmed CV `facts.json` entries (complete PII-scrubbed candidate ground truth):\n"
        f"{scrubbed_all_facts_block}\n\n"
        f"Subset directly cited in draft slots:\n"
        f"{scrubbed_cited_block}\n\n"
        f"Dynamic draft slots & metadata to audit:\n{dynamic_slots_json}\n\n"
        f"Target job posting:\n{posting_text}"
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ], deterministic_viols


def audit_cover_letter(
    conn: sqlite3.Connection,
    job: dict[str, Any],
    draft: DraftLetterResult,
    *,
    router: ModelRouter | None = None,
    settings: dict[str, Any] | None = None,
    facts_by_id: dict[str, dict[str, Any]] | None = None,
    template_spec: TemplateSpec | None = None,
    facts_path: Path = DEFAULT_FACTS_JSON,
    template_md_path: Path = DEFAULT_TEMPLATE_MD,
    rules_md_path: Path = DEFAULT_RULES_MD,
    settings_path: Path = DEFAULT_SETTINGS_PATH,
    models_path: Path = DEFAULT_MODELS_PATH,
) -> CriticAuditResult:
    """Run one pinned cross-family Gate 2 critic audit pass without fallback."""
    active_router = router or ModelRouter(models_path=models_path)
    critic_model = active_router.config.critic_id
    active_settings, facts_map, spec, rules_text = _resolve_critic_inputs(
        conn,
        settings=settings,
        facts_by_id=facts_by_id,
        template_spec=template_spec,
        facts_path=facts_path,
        template_md_path=template_md_path,
        rules_md_path=rules_md_path,
        settings_path=settings_path,
    )
    same_family, approval_req = compute_family_consistency(draft, active_router, active_settings)

    posting_text = build_full_posting_text(job)
    messages, det_viols = build_critic_messages(
        posting_text, draft, facts_map, spec, rules_text
    )

    completion = active_router.complete_json(
        conn,
        "critic",
        messages,
        schema=CRITIC_SCHEMA,
        schema_name="critic_audit",
        temperature=0.0,
        allow_semantic_retry=True,
        pinned_model=critic_model,
        allow_fallback=False,
    )
    resp = completion.response
    parsed = completion.parsed

    if parsed is None:
        viols = list(det_viols)
        viols.append(
            {
                "category": "tone_or_rule_violation",
                "slot": "body",
                "quote": "",
                "cited_fact_ids": [],
                "explanation": "; ".join(completion.violations) or "Critic failed to return valid JSON.",
                "repair_instruction": "Regenerate clean grounded letter and re-run Gate 2 critic.",
            }
        )
        return CriticAuditResult(
            passed=False,
            violations=viols,
            summary="Gate 2 critic could not produce schema-valid JSON audit; failing closed.",
            model_used=resp.model_used,
            critic_family=active_router.config.critic_family,
            drafter_model=draft.model_used,
            same_family_degraded=same_family,
            approval_required=True,
            json_retry_used=completion.retry_used,
            attempts=list(resp.attempts),
            usage=dict(resp.usage),
        )

    llm_viols = [
        {
            "category": str(v["category"]),
            "slot": str(v.get("slot") or "body"),
            "quote": str(v.get("quote") or ""),
            "cited_fact_ids": [str(fid) for fid in (v.get("cited_fact_ids") or [])],
            "explanation": normalize_text(str(v["explanation"])),
            "repair_instruction": normalize_text(str(v["repair_instruction"])),
        }
        for v in (parsed.get("violations") or [])
    ]
    all_viols = [*det_viols, *llm_viols]
    summary = normalize_text(str(parsed.get("summary") or ""))

    if not parsed.get("passed") and not all_viols:
        all_viols.append(
            {
                "category": "tone_or_rule_violation",
                "slot": "body",
                "quote": "",
                "cited_fact_ids": [],
                "explanation": summary or "Critic marked draft as failed.",
                "repair_instruction": "Tighten claims strictly to cited [FACT-n] text and rules.",
            }
        )

    passed = bool(parsed.get("passed")) and len(all_viols) == 0
    return CriticAuditResult(
        passed=passed,
        violations=all_viols,
        summary=summary or ("Passed Gate 2 audit." if passed else "Failed Gate 2 audit."),
        model_used=resp.model_used,
        critic_family=active_router.config.critic_family,
        drafter_model=draft.model_used,
        same_family_degraded=same_family,
        approval_required=approval_req,
        json_retry_used=completion.retry_used,
        attempts=list(resp.attempts),
        usage=dict(resp.usage),
    )


def _persist_critic_state(
    conn: sqlite3.Connection,
    job_id: int,
    result: CritiqueWorkflowResult,
    facts_map: dict[str, dict[str, Any]],
    *,
    output_path: str | None = None,
    backup_path: Path | None = DEFAULT_BACKUP_PATH,
) -> int:
    """Persist Gate 1 + Gate 2 letter state to SQLite outputs/output_facts and atomic backup."""
    # Ensure draft fields reflect final blocked/approval/flag/family flags cleanly.
    result.draft.export_blocked = result.export_blocked
    result.draft.flag = result.flag
    result.draft.same_family_degraded = result.same_family_degraded
    result.draft.approval_required = result.approval_required
    result.draft.repair_retry_used = bool(
        result.draft.repair_retry_used or result.repair_retry_used
    )

    output_id = _persist_draft_output(
        conn,
        job_id,
        result.draft,
        facts_map,
        output_path=output_path,
        backup_path=None,
    )
    row = conn.execute(
        "SELECT body FROM outputs WHERE id = ?",
        (output_id,),
    ).fetchone()
    body_payload = json.loads(row["body"]) if row and row["body"] else {}
    body_payload["gate2"] = result.audit.to_dict()
    body_payload["export_blocked"] = result.export_blocked
    body_payload["flag"] = result.flag
    body_payload["same_family_degraded"] = result.same_family_degraded
    body_payload["approval_required"] = result.approval_required
    body_payload["critic_repair_used"] = result.repair_retry_used

    with conn:
        conn.execute(
            """
            UPDATE outputs
               SET included = ?,
                   body = ?,
                   created_at = ?
             WHERE id = ?
            """,
            (
                result.included,
                json.dumps(body_payload, ensure_ascii=False),
                utc_now_iso(),
                output_id,
            ),
        )

    if backup_path is not None:
        backup_ledger(conn, backup_path=backup_path)
    return output_id


def critique_and_repair(
    conn: sqlite3.Connection,
    job: dict[str, Any],
    draft: DraftLetterResult,
    *,
    router: ModelRouter | None = None,
    settings: dict[str, Any] | None = None,
    confirmed_facts: Sequence[dict[str, Any]] | None = None,
    facts_by_id: dict[str, dict[str, Any]] | None = None,
    template_spec: TemplateSpec | None = None,
    eligibility_requirements: Sequence[dict[str, Any]] | None = None,
    facts_path: Path = DEFAULT_FACTS_JSON,
    template_md_path: Path = DEFAULT_TEMPLATE_MD,
    rules_md_path: Path = DEFAULT_RULES_MD,
    settings_path: Path = DEFAULT_SETTINGS_PATH,
    models_path: Path = DEFAULT_MODELS_PATH,
    current_date: str | None = None,
    persist: bool = True,
    output_path: str | None = None,
    backup_path: Path | None = DEFAULT_BACKUP_PATH,
) -> CritiqueWorkflowResult:
    """Audit draft via Gate 2 critic; trigger at most 1 repair pass via draft_letter; fail closed with [[Check this]]."""
    active_router = router or ModelRouter(models_path=models_path)
    active_settings, facts_map, spec, _ = _resolve_critic_inputs(
        conn,
        settings=settings,
        facts_by_id=facts_by_id,
        template_spec=template_spec,
        facts_path=facts_path,
        template_md_path=template_md_path,
        rules_md_path=rules_md_path,
        settings_path=settings_path,
    )
    raw_job_id = job.get("id")
    job_id = int(raw_job_id) if raw_job_id is not None else draft.job_id

    same_family, approval_req = compute_family_consistency(draft, active_router, active_settings)

    # Pre-blocked draft (failed Gate 1 or already flagged): fail closed without unblocking.
    has_check_flag = any(CHECK_THIS_FLAG in str(v) for v in draft.slots.values())
    if not draft.gate1_passed or draft.export_blocked or has_check_flag:
        blocked_draft = draft
        blocked_audit = CriticAuditResult(
            passed=False,
            violations=[
                {
                    "category": "tone_or_rule_violation",
                    "slot": "opening_hook",
                    "quote": CHECK_THIS_FLAG if has_check_flag else "",
                    "cited_fact_ids": [],
                    "explanation": "Draft failed Gate 1 or was already marked export_blocked prior to Gate 2.",
                    "repair_instruction": "Fix upstream Gate 1 violations and regenerate draft.",
                }
            ],
            summary="Skipped Gate 2 pass because Gate 1 failed; export remains blocked.",
            model_used=active_router.config.critic_id,
            critic_family=active_router.config.critic_family,
            drafter_model=draft.model_used,
            same_family_degraded=same_family,
            approval_required=True,
            json_retry_used=False,
            attempts=[],
            usage={},
        )
        res = CritiqueWorkflowResult(
            job_id=job_id,
            draft=blocked_draft,
            audit=blocked_audit,
            initial_audit=None,
            passed=False,
            export_blocked=True,
            flag=CHECK_THIS_FLAG,
            repair_retry_used=False,
            same_family_degraded=same_family,
            approval_required=True,
            included=0,
            output_id=None,
        )
        if persist and job_id is not None:
            res.output_id = _persist_critic_state(
                conn, job_id, res, facts_map, output_path=output_path, backup_path=backup_path
            )
        return res

    audit1 = audit_cover_letter(
        conn,
        job,
        draft,
        router=active_router,
        settings=active_settings,
        facts_by_id=facts_map,
        template_spec=spec,
        facts_path=facts_path,
        template_md_path=template_md_path,
        rules_md_path=rules_md_path,
        settings_path=settings_path,
        models_path=models_path,
    )

    if audit1.passed:
        res = CritiqueWorkflowResult(
            job_id=job_id,
            draft=draft,
            audit=audit1,
            initial_audit=audit1,
            passed=True,
            export_blocked=False,
            flag=None,
            repair_retry_used=False,
            same_family_degraded=audit1.same_family_degraded,
            approval_required=audit1.approval_required,
            included=1,
            output_id=None,
        )
        if persist and job_id is not None:
            res.output_id = _persist_critic_state(
                conn, job_id, res, facts_map, output_path=output_path, backup_path=backup_path
            )
        return res

    # Targeted single repair pass via draft_letter + automatic Gate 1 re-check.
    repaired_draft = repair_draft_with_feedback(
        conn,
        job,
        draft,
        audit1.violations,
        router=active_router,
        settings=active_settings,
        confirmed_facts=confirmed_facts,
        facts_by_id=facts_map,
        template_spec=spec,
        eligibility_requirements=eligibility_requirements,
        facts_path=facts_path,
        template_md_path=template_md_path,
        rules_md_path=rules_md_path,
        settings_path=settings_path,
        models_path=models_path,
        current_date=current_date,
        persist=False,
    )

    same_family_final, approval_final = compute_family_consistency(
        repaired_draft,
        active_router,
        active_settings,
        prior_same_family=audit1.same_family_degraded,
        prior_approval=audit1.approval_required,
    )

    if repaired_draft.gate1_passed:
        audit2 = audit_cover_letter(
            conn,
            job,
            repaired_draft,
            router=active_router,
            settings=active_settings,
            facts_by_id=facts_map,
            template_spec=spec,
            facts_path=facts_path,
            template_md_path=template_md_path,
            rules_md_path=rules_md_path,
            settings_path=settings_path,
            models_path=models_path,
        )
        same_family_final = bool(same_family_final or audit2.same_family_degraded)
        approval_final = bool(approval_final or audit2.approval_required)
        audit2.same_family_degraded = same_family_final
        audit2.approval_required = approval_final
    else:
        gate1_viols = [
            {
                "category": "tone_or_rule_violation",
                "slot": str(v.get("slot") or "body"),
                "quote": "",
                "cited_fact_ids": [],
                "explanation": str(v.get("message") or v.get("code") or "Gate 1 check failed after repair"),
                "repair_instruction": "Fix Gate 1 citation/length rule manually.",
            }
            for v in (repaired_draft.gate1.get("violations") or [])
        ]
        audit2 = CriticAuditResult(
            passed=False,
            violations=gate1_viols,
            summary="Targeted repair failed Gate 1 deterministic checks; export blocked.",
            model_used=active_router.config.critic_id,
            critic_family=active_router.config.critic_family,
            drafter_model=repaired_draft.model_used,
            same_family_degraded=same_family_final,
            approval_required=True,
            json_retry_used=False,
            attempts=[],
            usage={},
        )

    final_passed = bool(repaired_draft.gate1_passed and audit2.passed)
    if not final_passed:
        flag: str | None = CHECK_THIS_FLAG
        export_blocked = True
        included = 0
        approval_final = True
        audit2.approval_required = True
    else:
        flag = None
        export_blocked = False
        included = 1

    res = CritiqueWorkflowResult(
        job_id=job_id,
        draft=repaired_draft,
        audit=audit2,
        initial_audit=audit1,
        passed=final_passed,
        export_blocked=export_blocked,
        flag=flag,
        repair_retry_used=True,
        same_family_degraded=same_family_final,
        approval_required=approval_final,
        included=included,
        output_id=None,
    )
    if persist and job_id is not None:
        res.output_id = _persist_critic_state(
            conn, job_id, res, facts_map, output_path=output_path, backup_path=backup_path
        )
    return res


def _load_saved_draft(conn: sqlite3.Connection, job_id: int) -> DraftLetterResult | None:
    row = conn.execute(
        "SELECT body FROM outputs WHERE job_id = ? AND kind = 'letter'",
        (job_id,),
    ).fetchone()
    if row is None or not row["body"]:
        return None
    body = json.loads(row["body"])
    gate1 = body.get("gate1") or {}
    return DraftLetterResult(
        job_id=job_id,
        language=str(body.get("language") or "de"),
        posting_requests_salary=bool(body.get("posting_requests_salary")),
        slots=dict(body.get("slots") or {}),
        cited_fact_ids=list(body.get("cited_fact_ids") or []),
        gaps=list(body.get("gaps") or []),
        gate1=gate1,
        gate1_passed=bool(gate1.get("passed")),
        export_blocked=bool(body.get("export_blocked")),
        flag=body.get("flag"),
        repair_retry_used=bool(body.get("repair_retry_used")),
        json_retry_used=bool(body.get("json_retry_used")),
        model_used=str(body.get("model_used") or ""),
        primary_model=str(body.get("primary_model") or ""),
        fallback_used=bool(body.get("fallback_used")),
        same_family_degraded=bool(body.get("same_family_degraded")),
        approval_required=bool(body.get("approval_required")),
        attempts=[],
        usage={},
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 6 Gate 2 critic & targeted repair")
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--backup-path", type=Path, default=DEFAULT_BACKUP_PATH)
    parser.add_argument("--facts-path", type=Path, default=DEFAULT_FACTS_JSON)
    parser.add_argument("--template-md", type=Path, default=DEFAULT_TEMPLATE_MD)
    parser.add_argument("--rules-md", type=Path, default=DEFAULT_RULES_MD)
    parser.add_argument("--settings-path", type=Path, default=DEFAULT_SETTINGS_PATH)
    parser.add_argument("--models-path", type=Path, default=DEFAULT_MODELS_PATH)
    parser.add_argument("--job-id", type=int, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _parse_args(argv)
    conn = connect(db_path=args.db_path)
    try:
        row = conn.execute(
            "SELECT id, company, title, description, skills FROM jobs WHERE id = ?",
            (args.job_id,),
        ).fetchone()
        if row is None:
            print(json.dumps({"error": f"Job ID {args.job_id} not found"}), file=sys.stderr)
            return 2
        saved_draft = _load_saved_draft(conn, args.job_id)
        if saved_draft is None:
            print(
                json.dumps({"error": f"No persisted draft found for job ID {args.job_id}"}),
                file=sys.stderr,
            )
            return 2
        res = critique_and_repair(
            conn,
            dict(row),
            saved_draft,
            facts_path=args.facts_path,
            template_md_path=args.template_md,
            rules_md_path=args.rules_md,
            settings_path=args.settings_path,
            models_path=args.models_path,
            backup_path=args.backup_path,
        )
        print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
        return 0 if res.passed else 1
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
