"""Stage 6 cover letter drafter with inline [FACT-n] citations, gaps extraction, and Gate 1 repair."""

from __future__ import annotations

import argparse
import json
import logging
import re
import sqlite3
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Final, Sequence

if __package__:
    from .check_letter import (
        ALL_BODY_SLOTS,
        DEFAULT_FACTS_JSON,
        DEFAULT_TEMPLATE_MD,
        FACTUAL_BODY_SLOTS,
        REQUIRED_PLACEHOLDERS,
        SLOT_CHAR_CAPS,
        TemplateSpec,
        load_facts_map,
        load_template_spec,
        validate_draft,
    )
    from .common.jsonutil import parse_and_validate_json
    from .common.ledger import DEFAULT_BACKUP_PATH, DEFAULT_DB_PATH, backup_ledger, connect
    from .common.models import DEFAULT_MODELS_PATH, ModelRouter
    from .common.textnorm import normalize_text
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
        ALL_BODY_SLOTS,
        DEFAULT_FACTS_JSON,
        DEFAULT_TEMPLATE_MD,
        FACTUAL_BODY_SLOTS,
        REQUIRED_PLACEHOLDERS,
        SLOT_CHAR_CAPS,
        TemplateSpec,
        load_facts_map,
        load_template_spec,
        validate_draft,
    )
    from common.jsonutil import parse_and_validate_json
    from common.ledger import DEFAULT_BACKUP_PATH, DEFAULT_DB_PATH, backup_ledger, connect
    from common.models import DEFAULT_MODELS_PATH, ModelRouter
    from common.textnorm import normalize_text
    from eligibility import build_full_posting_text, format_scrubbed_facts_block
    from score_jobs import (
        DEFAULT_SETTINGS_PATH,
        load_confirmed_facts,
        load_settings,
        utc_now_iso,
    )

logger = logging.getLogger(__name__)

DEFAULT_RULES_MD: Final[Path] = Path("/workspace/template/cover-letter.rules.md")
CHECK_THIS_FLAG: Final[str] = "[[Check this]]"

_FACT_TAG_RE: Final[re.Pattern[str]] = re.compile(r"\[(FACT-\d+)\]")

_DE_STOPWORDS_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:und|für|mit|wir|sie|ihre|ihren|ihrer|oder|werden|studium|kenntnisse|"
    r"werkstudent|ausschreibung|bewerbung|arbeitszeit|deutsch|anforderungen|"
    r"aufgaben|profil|abgeschlossenes|erfahrung|wünschenswert|standort)\b",
    flags=re.IGNORECASE | re.UNICODE,
)
_EN_STOPWORDS_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:and|the|for|with|you|your|our|will|requirements|responsibilities|"
    r"apply|working|students|experience|position|skills|fluent|bachelor|master)\b",
    flags=re.IGNORECASE | re.UNICODE,
)
_SALARY_REQUEST_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:gehaltsvorstellung|gehaltsvorstellungen|gehaltswunsch|gehaltserwartung|"
    r"vergütungsvorstellung|lohnvorstellung|stundensatzvorstellung|"
    r"salary\s+expectation|salary\s+expectations|expected\s+salary|"
    r"desired\s+salary|compensation\s+expectation)\b",
    flags=re.IGNORECASE | re.UNICODE,
)

DRAFT_SCHEMA: Final[dict[str, Any]] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "language": {"type": "string", "enum": ["de", "en"]},
        "slots": {
            "type": "object",
            "additionalProperties": False,
            "properties": {name: {"type": "string"} for name in REQUIRED_PLACEHOLDERS},
            "required": list(REQUIRED_PLACEHOLDERS),
        },
        "missing_requirements": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "requirement": {"type": "string", "minLength": 1},
                    "reason": {"type": "string", "minLength": 1},
                    "severity": {
                        "type": "string",
                        "enum": ["must_have", "nice_to_have", "unclear"],
                    },
                },
                "required": ["requirement", "reason", "severity"],
            },
        },
    },
    "required": ["language", "slots", "missing_requirements"],
}


@dataclass(slots=True)
class DraftLetterResult:
    """Output of Stage 6 cover letter drafting and Gate 1 validation."""

    job_id: int | None
    language: str
    posting_requests_salary: bool
    slots: dict[str, str]
    cited_fact_ids: list[str]
    gaps: list[dict[str, str]]
    gate1: dict[str, Any]
    gate1_passed: bool
    export_blocked: bool
    flag: str | None
    repair_retry_used: bool
    json_retry_used: bool
    model_used: str
    primary_model: str
    fallback_used: bool
    same_family_degraded: bool
    approval_required: bool
    attempts: list[dict[str, Any]]
    usage: dict[str, Any]


def detect_posting_language(posting_text: str) -> str:
    """Detect whether the job posting is primarily German ('de') or English ('en')."""
    norm = normalize_text(posting_text)
    de_hits = len(_DE_STOPWORDS_RE.findall(norm))
    en_hits = len(_EN_STOPWORDS_RE.findall(norm))
    return "en" if en_hits > de_hits else "de"


def detect_salary_request(posting_text: str) -> bool:
    """Return True only when the posting explicitly requests salary expectations."""
    return bool(_SALARY_REQUEST_RE.search(normalize_text(posting_text)))


def default_current_date_str(language: str = "de") -> str:
    """Return today's date formatted for formal DIN or English cover letters."""
    now = datetime.now()
    if language == "de":
        return now.strftime("%d.%m.%Y")
    return now.strftime("%Y-%m-%d")


_TRAILING_FACT_PUNCT_RE: Final[re.Pattern[str]] = re.compile(
    r"([.!?])([ \t]+)((?:\[FACT-\d+\](?:[ \t]*\[FACT-\d+\])*))"
)


def _normalize_trailing_fact_citations(text: str) -> str:
    """Move trailing `[FACT-n]` tags placed right after `.`/`!`/`?` before punctuation when uncited."""
    if not text or "[FACT-" not in text:
        return text

    out = text
    # Iterate left-to-right repeatedly because earlier replacements shift indices cleanly.
    search_from = 0
    while True:
        match = _TRAILING_FACT_PUNCT_RE.search(out, search_from)
        if match is None:
            break
        punct_pos = match.start(1)
        prev_boundary = max(out.rfind(".", 0, punct_pos), out.rfind("!", 0, punct_pos), out.rfind("?", 0, punct_pos))
        span_start = 0 if prev_boundary == -1 else prev_boundary + 1
        preceding_span = out[span_start:punct_pos]
        if "[FACT-" in preceding_span or not preceding_span.strip():
            search_from = match.end()
            continue
        punct = match.group(1)
        tags = re.sub(r"\s+", " ", match.group(3).strip())
        before = out[:punct_pos].rstrip()
        after = out[match.end():]
        if after and not after[0].isspace():
            after = " " + after
        replaced = f"{before} {tags}{punct}{after}"
        search_from = len(before) + 1 + len(tags) + len(punct)
        out = replaced
    return out


def _normalize_body_slots_citations(slots: dict[str, str]) -> dict[str, str]:
    normalized = dict(slots)
    for slot_name in FACTUAL_BODY_SLOTS:
        if slot_name in normalized:
            normalized[slot_name] = _normalize_trailing_fact_citations(normalized[slot_name])
    return normalized


def extract_cited_fact_ids(slots: dict[str, str]) -> list[str]:
    """Return sorted unique [FACT-n] IDs cited across body slots."""
    seen: set[str] = set()
    for slot_name in ALL_BODY_SLOTS:
        for fid in _FACT_TAG_RE.findall(slots.get(slot_name, "")):
            seen.add(fid)
    return sorted(seen, key=lambda s: int(s.split("-")[1]) if "-" in s else 0)


def _merge_gaps(
    llm_gaps: Sequence[dict[str, Any]],
    eligibility_requirements: Sequence[dict[str, Any]] | None,
) -> list[dict[str, str]]:
    """Merge drafter missing_requirements with Stage 5 eligibility gaps/unclear items."""
    merged: list[dict[str, str]] = []
    seen_keys: set[str] = set()

    for item in llm_gaps:
        req = normalize_text(str(item.get("requirement") or "")).strip()
        if not req:
            continue
        key = req.lower()
        if key in seen_keys:
            continue
        seen_keys.add(key)
        merged.append(
            {
                "requirement": req,
                "reason": normalize_text(str(item.get("reason") or "Not covered in confirmed facts.")),
                "severity": str(item.get("severity") or "unclear"),
            }
        )

    for item in eligibility_requirements or []:
        if not isinstance(item, dict):
            continue
        status = str(item.get("status") or "").lower()
        if status not in ("gap", "unclear"):
            continue
        req = normalize_text(str(item.get("requirement") or "")).strip()
        if not req:
            continue
        key = req.lower()
        if key in seen_keys:
            continue
        seen_keys.add(key)
        merged.append(
            {
                "requirement": req,
                "reason": f"Stage 5 eligibility status='{status}' without full fact coverage.",
                "severity": "must_have" if str(item.get("kind")) == "must_have" else "unclear",
            }
        )

    return merged


def _load_stage5_requirements(conn: sqlite3.Connection, job_id: int | None) -> list[dict[str, Any]]:
    if job_id is None:
        return []
    row = conn.execute(
        "SELECT requirements_json FROM eligibility WHERE job_id = ?",
        (job_id,),
    ).fetchone()
    if row is None or not row["requirements_json"]:
        return []
    try:
        loaded = json.loads(row["requirements_json"])
    except json.JSONDecodeError:
        return []
    if isinstance(loaded, list):
        return loaded
    if isinstance(loaded, dict) and isinstance(loaded.get("requirements"), list):
        return loaded["requirements"]
    return []


def build_draft_messages(
    posting_text: str,
    confirmed_facts: Sequence[dict[str, Any]],
    *,
    language: str,
    posting_requests_salary: bool,
    template_spec: TemplateSpec,
    rules_text: str,
    eligibility_requirements: Sequence[dict[str, Any]] | None = None,
    current_date: str | None = None,
) -> list[dict[str, str]]:
    """Build Stage 6 prompt grounding the drafter in confirmed facts, rules, and template."""
    facts_block = format_scrubbed_facts_block(confirmed_facts)
    date_str = current_date or default_current_date_str(language)
    layout = template_spec.layouts.get(language, {})
    body_sections = (
        "opening_and_academic_status",
        "academic_foundation_and_skill_bridge",
        "practical_experience",
        "company_fit_and_value",
        "availability_and_closing_cta",
    )
    anchors = [
        cleaned
        for sec in body_sections
        if (cleaned := re.sub(r"\{\{[a-zA-Z0-9_]+\}\}", "", layout.get(sec, "")).strip())
    ]
    caps_lines = "\n".join(
        f"  - {slot}: max {SLOT_CHAR_CAPS[slot]} chars" for slot in REQUIRED_PLACEHOLDERS
    )

    known_gaps_text = ""
    if eligibility_requirements:
        gap_items = [
            f"- {r.get('requirement')} (kind={r.get('kind')}, status={r.get('status')})"
            for r in eligibility_requirements
            if isinstance(r, dict) and r.get("status") in ("gap", "unclear")
        ]
        if gap_items:
            known_gaps_text = "\nStage 5 detected potential gaps/unclear items:\n" + "\n".join(gap_items)

    lang_instruction = (
        "Write strictly in formal German ('de')."
        if language == "de"
        else "Write strictly in clear, professional English ('en')."
    )
    salary_instruction = (
        "The posting explicitly asks about salary; mention expectations ONLY if grounded in confirmed facts."
        if posting_requests_salary
        else "The posting does NOT request salary expectations — do NOT mention salary, Gehalt, Vergütung, compensation, or hourly rates anywhere."
    )
    contact_default = "Personalabteilung" if language == "de" else "Hiring Team"
    salutation_default = "Sehr geehrte Damen und Herren," if language == "de" else "Dear Hiring Team,"
    street_default = "Online-Bewerbung" if language == "de" else "Online Application"
    ref_default = "Ihre Stellenausschreibung" if language == "de" else "Your job posting"
    city_default = "Remote"

    system_prompt = (
        "You are an expert bilingual German/English cover letter writer generating ONLY strict JSON.\n"
        f"{lang_instruction}\n"
        f"Target language code MUST be '{language}'.\n\n"
        "NON-NEGOTIABLE GATE 1 RULES:\n"
        "1. Populate ALL 15 template slots under `slots` as NON-EMPTY strings respecting EVERY character cap:\n"
        f"{caps_lines}\n"
        "2. `opening_hook`, `academic_skill_bridge`, `practical_experience_paragraph`, and "
        "`company_fit_value_paragraph` are FACTUAL slots. EVERY sentence in those 4 slots MUST "
        "contain inline `[FACT-n]` tag(s) INSIDE the sentence BEFORE the ending period — NEVER after `.`!\n"
        "   * GOOD: 'Ich programmiere sicher in C++20 und Python [FACT-31] [FACT-32].'\n"
        "   * BAD:  'Ich programmiere sicher in C++20 und Python. [FACT-31] [FACT-32]'\n"
        "3. GROUNDING OVERLAP: Every sentence in the 4 factual slots MUST strongly reflect keywords "
        "from its cited `[FACT-n]` IDs AND every number/version/year/level (e.g. '20' in 'C++20', '2026', '50' in 'CS50', 'B1') "
        "MUST appear inside the exact `[FACT-n]` entry cited by THAT SAME sentence! Do NOT cite only generic words — cite the exact `[FACT-n]` ID for EVERY skill, status, degree, or tool named in that sentence.\n"
        "   * GOOD opening_hook: 'Als erfahrener Projektmitarbeiter verbinde ich fundierte Fachkenntnisse mit praktischer Umsetzungserfahrung für Ihr Team [FACT-1] [FACT-2].'\n"
        "4. `closing_availability_and_cta`: write ONE concise, active, confident closing CTA sentence "
        "(e.g. 'Über die Einladung zu einem persönlichen Gespräch freue ich mich sehr.' in German or "
        "'I look forward to discussing my application in a personal interview.' in English) with NO "
        "numbers, NO ungrounded availability claims, NO hedging, and NO gratitude filler.\n"
        "5. NEVER repeat locked fixed boilerplate already present in the template:\n"
        + "\n".join(f"   * Fixed anchor: {a}" for a in anchors)
        + "\n6. STRICT 1-PAGE LENGTH BUDGET: Keep all 5 dynamic body slots COMBINED concise (around 900–1500 characters / 130–240 words) so the total document stays <= 2000 chars and <= 46 lines:\n"
        "   * opening_hook: 1–2 crisp sentences (~120–210 chars)\n"
        "   * academic_skill_bridge: 1–2 concise sentences (~140–240 chars)\n"
        "   * practical_experience_paragraph: 2–3 concise sentences (~220–420 chars)\n"
        "   * company_fit_value_paragraph: 1–2 crisp sentences (~150–340 chars)\n"
        "   * closing_availability_and_cta: 1 short CTA sentence (~60–140 chars)\n"
        "7. NEVER empty strings and NEVER invent facts, metrics, employers, contact names, ZIP codes, or street addresses! "
        f"When absent from the posting, use exact safe defaults: department_name='Recruiting', "
        f"contact_person='{contact_default}', salutation='{salutation_default}', "
        f"company_street='{street_default}', postal_code='-', city='{city_default}' (or city named in posting), "
        f"reference_and_source_line='{ref_default}', current_date='{date_str}'.\n"
        "8. NO hedging words (eventuell, vielleicht, möglicherweise, könnte, würde, dürfte, falls Sie, "
        "ich hoffe, ich glaube, maybe, perhaps, might, I hope, I think, thank you in advance, "
        "thank you for your consideration) and NO clichés (teamplayer, hochmotiviert, leidenschaftlich, "
        "fast learner, team player, passionate, dynamic team, proven track record).\n"
        "9. NEVER use dotted abbreviations anywhere inside body text (FORBIDDEN: 'B.A.', 'B.Sc.', 'M.Sc.', 'z. B.', 'bzw.', 'u. a.', 'inkl.', 'ca.', 'Dr.') "
        "because periods before capitalized words split sentences during citation checks! Always spell out 'Bachelor', 'Bachelorstudium', 'Bachelor of Science', or 'zum Beispiel' without periods.\n"
        f"10. {salary_instruction}\n"
        "11. Put any posting requirements NOT provable from the confirmed facts into "
        "`missing_requirements` instead of stretching or fabricating claims."
    )

    user_prompt = (
        f"Rules summary:\n{rules_text[:1600]}\n\n"
        "Confirmed CV facts (ONLY source of truth for factual claims):\n"
        f"{facts_block}"
        f"{known_gaps_text}\n\n"
        "Full job posting:\n"
        f"{posting_text}"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _validate_with_language(
    draft_payload: dict[str, Any],
    expected_language: str,
    facts_by_id: dict[str, dict[str, Any]],
    template_spec: TemplateSpec,
) -> dict[str, Any]:
    gate1 = validate_draft(
        draft_payload,
        facts_by_id=facts_by_id,
        template_spec=template_spec,
    )
    violations = list(gate1.get("violations") or [])
    if draft_payload.get("language") != expected_language:
        violations.insert(
            0,
            {
                "code": "LANGUAGE_MISMATCH",
                "slot": "language",
                "message": (
                    f"Expected letter language {expected_language!r} matching the job posting, "
                    f"got {draft_payload.get('language')!r}."
                ),
            },
        )
    return {
        "passed": len(violations) == 0,
        "violation_count": len(violations),
        "violations": violations,
        "metrics": gate1.get("metrics") or {},
    }


def _persist_draft_output(
    conn: sqlite3.Connection,
    job_id: int,
    result: DraftLetterResult,
    facts_by_id: dict[str, dict[str, Any]],
    *,
    output_path: str | None = None,
    backup_path: Path | None = DEFAULT_BACKUP_PATH,
) -> int:
    path_str = output_path or f"/workspace/out/job_{job_id}/draft_letter.json"
    included = 1 if (result.gate1_passed and not result.export_blocked) else 0
    body_payload = {
        "language": result.language,
        "posting_requests_salary": result.posting_requests_salary,
        "slots": result.slots,
        "cited_fact_ids": result.cited_fact_ids,
        "gaps": result.gaps,
        "gate1": result.gate1,
        "export_blocked": result.export_blocked,
        "flag": result.flag,
        "model_used": result.model_used,
        "primary_model": result.primary_model,
        "fallback_used": result.fallback_used,
        "same_family_degraded": result.same_family_degraded,
        "approval_required": result.approval_required,
        "json_retry_used": result.json_retry_used,
        "repair_retry_used": result.repair_retry_used,
    }
    now_iso = utc_now_iso()

    with conn:
        conn.execute(
            """
            INSERT INTO outputs (job_id, kind, path, included, body, reviewed_at, created_at)
            VALUES (?, 'letter', ?, ?, ?, NULL, ?)
            ON CONFLICT(job_id, kind) DO UPDATE SET
                path = excluded.path,
                included = excluded.included,
                body = excluded.body,
                created_at = excluded.created_at
            """,
            (
                job_id,
                path_str,
                included,
                json.dumps(body_payload, ensure_ascii=False),
                now_iso,
            ),
        )
        out_row = conn.execute(
            "SELECT id FROM outputs WHERE job_id = ? AND kind = 'letter'",
            (job_id,),
        ).fetchone()
        output_id = int(out_row["id"])
        conn.execute("DELETE FROM output_facts WHERE output_id = ?", (output_id,))
        for fid in result.cited_fact_ids:
            fact_entry = facts_by_id.get(fid)
            if fact_entry is not None:
                conn.execute(
                    """
                    INSERT INTO output_facts (output_id, fact_id, fact_text_snapshot)
                    VALUES (?, ?, ?)
                    """,
                    (output_id, fid, str(fact_entry["text"])),
                )

    if backup_path is not None:
        backup_ledger(conn, backup_path=backup_path)

    return output_id


def _resolve_draft_context(
    conn: sqlite3.Connection,
    job: dict[str, Any],
    *,
    settings: dict[str, Any] | None,
    confirmed_facts: Sequence[dict[str, Any]] | None,
    facts_by_id: dict[str, dict[str, Any]] | None,
    template_spec: TemplateSpec | None,
    eligibility_requirements: Sequence[dict[str, Any]] | None,
    facts_path: Path,
    template_md_path: Path,
    rules_md_path: Path,
    settings_path: Path,
    language_override: str | None,
) -> dict[str, Any]:
    """Load settings, confirmed facts, template spec, rules, Stage 5 gaps, and posting metadata."""
    active_settings = settings if settings is not None else load_settings(settings_path)
    if confirmed_facts is None:
        _, loaded_facts = load_confirmed_facts(conn, facts_path=facts_path)
        facts_list = loaded_facts
    else:
        facts_list = list(confirmed_facts)

    if facts_by_id is None:
        facts_map = {str(f["id"]): dict(f) for f in facts_list}
        if facts_path.exists():
            # Keep confirmed map consistent with disk when DB table isn't populated.
            disk_map = load_facts_map(facts_path)
            if not facts_map:
                facts_map = {fid: val for fid, val in disk_map.items() if val.get("confirmed")}
    else:
        facts_map = facts_by_id

    spec = template_spec or load_template_spec(template_md_path)
    rules_text = rules_md_path.read_text(encoding="utf-8") if rules_md_path.exists() else ""

    raw_job_id = job.get("id")
    job_id = int(raw_job_id) if raw_job_id is not None else None
    stage5_reqs = (
        list(eligibility_requirements)
        if eligibility_requirements is not None
        else _load_stage5_requirements(conn, job_id)
    )

    posting_text = build_full_posting_text(job)
    expected_lang = language_override or detect_posting_language(posting_text)
    posting_requests_salary = detect_salary_request(posting_text)
    return {
        "active_settings": active_settings,
        "facts_list": facts_list,
        "facts_map": facts_map,
        "spec": spec,
        "rules_text": rules_text,
        "job_id": job_id,
        "stage5_reqs": stage5_reqs,
        "posting_text": posting_text,
        "expected_lang": expected_lang,
        "posting_requests_salary": posting_requests_salary,
    }


def _evaluate_parsed_draft(
    parsed: dict[str, Any],
    *,
    expected_lang: str,
    posting_requests_salary: bool,
    facts_map: dict[str, dict[str, Any]],
    spec: TemplateSpec,
) -> tuple[dict[str, str], dict[str, Any], dict[str, Any]]:
    """Normalize slot citations and run Gate 1 validation."""
    slots = _normalize_body_slots_citations(
        {name: str(parsed["slots"].get(name, "")) for name in REQUIRED_PLACEHOLDERS}
    )
    draft_payload = {
        "language": str(parsed.get("language") or expected_lang),
        "posting_requests_salary": posting_requests_salary,
        "slots": slots,
    }
    gate1 = _validate_with_language(draft_payload, expected_lang, facts_map, spec)
    return slots, draft_payload, gate1


def _finalize_draft_result(
    conn: sqlite3.Connection,
    *,
    job_id: int | None,
    language: str,
    posting_requests_salary: bool,
    slots: dict[str, str],
    gate1: dict[str, Any],
    missing_requirements: Sequence[dict[str, Any]],
    stage5_reqs: Sequence[dict[str, Any]],
    resp: Any,
    attempts: list[dict[str, Any]],
    json_retry_used: bool,
    repair_retry_used: bool,
    active_settings: dict[str, Any],
    facts_map: dict[str, dict[str, Any]],
    persist: bool,
    output_path: str | None,
    backup_path: Path | None,
    force_same_family: bool = False,
    force_approval: bool = False,
    force_fallback: bool = False,
) -> DraftLetterResult:
    """Assemble DraftLetterResult with clean slots and manual-review metadata when Gate 1 fails."""
    gate1_passed = bool(gate1["passed"])
    export_blocked = not gate1_passed
    flag: str | None = CHECK_THIS_FLAG if export_blocked else None
    final_slots = dict(slots)

    cited_fact_ids = extract_cited_fact_ids(final_slots)
    gaps = _merge_gaps(missing_requirements, stage5_reqs)
    same_family = bool(force_same_family or resp.same_family_degraded)
    approval_req = bool(
        force_approval
        or same_family
        or str(active_settings.get("mode", "approval")).lower() == "approval"
    )
    result = DraftLetterResult(
        job_id=job_id,
        language=language,
        posting_requests_salary=posting_requests_salary,
        slots=final_slots,
        cited_fact_ids=cited_fact_ids,
        gaps=gaps,
        gate1=gate1,
        gate1_passed=gate1_passed,
        export_blocked=export_blocked,
        flag=flag,
        repair_retry_used=repair_retry_used,
        json_retry_used=json_retry_used,
        model_used=resp.model_used,
        primary_model=resp.primary_model,
        fallback_used=bool(force_fallback or resp.fallback_used or (resp.model_used != resp.primary_model)),
        same_family_degraded=same_family,
        approval_required=approval_req,
        attempts=attempts,
        usage=resp.usage,
    )
    if persist and job_id is not None:
        _persist_draft_output(
            conn,
            job_id,
            result,
            facts_map,
            output_path=output_path,
            backup_path=backup_path,
        )
    return result


def draft_cover_letter(
    conn: sqlite3.Connection,
    job: dict[str, Any],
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
    language_override: str | None = None,
    current_date: str | None = None,
    persist: bool = True,
    output_path: str | None = None,
    backup_path: Path | None = DEFAULT_BACKUP_PATH,
) -> DraftLetterResult:
    """Draft a bilingual DIN cover letter grounded in facts, enforcing Gate 1 with max 1 repair retry."""
    ctx = _resolve_draft_context(
        conn,
        job,
        settings=settings,
        confirmed_facts=confirmed_facts,
        facts_by_id=facts_by_id,
        template_spec=template_spec,
        eligibility_requirements=eligibility_requirements,
        facts_path=facts_path,
        template_md_path=template_md_path,
        rules_md_path=rules_md_path,
        settings_path=settings_path,
        language_override=language_override,
    )
    active_settings = ctx["active_settings"]
    facts_list = ctx["facts_list"]
    facts_map = ctx["facts_map"]
    spec = ctx["spec"]
    rules_text = ctx["rules_text"]
    job_id = ctx["job_id"]
    stage5_reqs = ctx["stage5_reqs"]
    posting_text = ctx["posting_text"]
    expected_lang = ctx["expected_lang"]
    posting_requests_salary = ctx["posting_requests_salary"]

    active_router = router or ModelRouter(models_path=models_path)
    messages = build_draft_messages(
        posting_text,
        facts_list,
        language=expected_lang,
        posting_requests_salary=posting_requests_salary,
        template_spec=spec,
        rules_text=rules_text,
        eligibility_requirements=stage5_reqs,
        current_date=current_date,
    )

    completion = active_router.complete_json(
        conn,
        "drafter",
        messages,
        schema=DRAFT_SCHEMA,
        schema_name="cover_letter_draft",
        temperature=0.1,
        allow_semantic_retry=True,
    )
    resp = completion.response
    parsed = completion.parsed
    attempts = list(resp.attempts)
    json_retry_used = completion.retry_used
    repair_retry_used = False

    if parsed is None:
        empty_slots = {name: "" for name in REQUIRED_PLACEHOLDERS}
        gate1 = {
            "passed": False,
            "violation_count": len(completion.violations) or 1,
            "violations": [
                {"code": "DRAFT_JSON_INVALID", "slot": None, "message": msg}
                for msg in (completion.violations or ["Failed to produce schema-valid JSON draft."])
            ],
            "metrics": {},
        }
        return _finalize_draft_result(
            conn,
            job_id=job_id,
            language=expected_lang,
            posting_requests_salary=posting_requests_salary,
            slots=empty_slots,
            gate1=gate1,
            missing_requirements=[],
            stage5_reqs=stage5_reqs,
            resp=resp,
            attempts=attempts,
            json_retry_used=json_retry_used,
            repair_retry_used=False,
            active_settings=active_settings,
            facts_map=facts_map,
            persist=persist,
            output_path=output_path,
            backup_path=backup_path,
        )

    slots, draft_payload, gate1 = _evaluate_parsed_draft(
        parsed,
        expected_lang=expected_lang,
        posting_requests_salary=posting_requests_salary,
        facts_map=facts_map,
        spec=spec,
    )
    force_same_family = bool(resp.same_family_degraded)
    force_fallback = bool(resp.fallback_used or (resp.model_used != resp.primary_model))

    if not gate1["passed"]:
        violation_lines = "\n".join(
            f"- [{v.get('category') or v.get('code')}] (slot={v.get('slot')}): {v.get('message')}"
            for v in gate1["violations"]
        )
        repair_prompt = (
            "Your cover letter draft FAILED Gate 1 deterministic checks.\n"
            "Exact violations to fix:\n"
            f"{violation_lines}\n\n"
            f"Current metrics: {json.dumps(gate1.get('metrics') or {}, ensure_ascii=False)}\n"
            "Fix EVERY listed violation strictly:\n"
            "- Put `[FACT-n]` BEFORE the ending period of EVERY sentence in opening_hook, "
            "academic_skill_bridge, practical_experience_paragraph, and company_fit_value_paragraph.\n"
            "- Make sentences shorter and tighter if exceeds_one_page failed: keep total_chars <= 2100, "
            "estimated_lines <= 45, body_words <= 220 (use 1-2 short crisp sentences per slot).\n"
            "- Make sure every number/term (e.g. '20' in C++20, '2026', 'B1') exists in that exact sentence's cited [FACT-n].\n"
            "- For any ungrounded_entity_or_employer_claim error: rewrite that flagged sentence using direct keywords from its cited [FACT-n] entries AND cite the [FACT-n] ID for every skill/status/role named in it.\n"
            "- NEVER use dotted abbreviations ('B.A.', 'B.Sc.', 'M.Sc.', 'z. B.', 'bzw.') — they break sentences! Replace 'B.A.'/'B.Sc.' with 'Bachelor' or 'Bachelorstudium' without dots.\n"
            "- Remove any hedging, clichés, unknown FACT IDs, or unsupported claims.\n"
            f"- Language MUST be '{expected_lang}'.\n"
            "Return ONLY the repaired JSON object strictly matching the schema."
        )
        repair_messages = [
            *messages,
            {"role": "assistant", "content": resp.content},
            {"role": "user", "content": repair_prompt},
        ]
        # Prefer the same model for Gate 1 repair coherence, while allowing congestion failover.
        repair_resp = active_router.invoke_role(
            conn,
            "drafter",
            repair_messages,
            schema=DRAFT_SCHEMA,
            schema_name="cover_letter_draft",
            temperature=0.0,
            pinned_model=resp.model_used,
            allow_fallback=True,
        )
        repair_retry_used = True
        attempts.extend(repair_resp.attempts)
        force_same_family = bool(force_same_family or repair_resp.same_family_degraded)
        force_fallback = bool(
            force_fallback
            or repair_resp.fallback_used
            or (repair_resp.model_used != repair_resp.primary_model)
        )
        repaired_parsed, repair_schema_viols = parse_and_validate_json(
            repair_resp.content, DRAFT_SCHEMA
        )
        if repaired_parsed is not None and not repair_schema_viols:
            parsed = repaired_parsed
            resp = repair_resp
            slots, draft_payload, gate1 = _evaluate_parsed_draft(
                parsed,
                expected_lang=expected_lang,
                posting_requests_salary=posting_requests_salary,
                facts_map=facts_map,
                spec=spec,
            )
            # If only length overflow remains (e.g., 1-3 lines over 1-page A4 limit), run 1 targeted condense pass.
            remaining_cats = {
                str(v.get("category") or v.get("code") or "")
                for v in (gate1.get("violations") or [])
            }
            if not gate1["passed"] and remaining_cats == {"exceeds_one_page"}:
                m_metrics = gate1.get("metrics") or {}
                condense_prompt = (
                    f"The draft passed all factual checks but barely exceeded 1 A4 page "
                    f"(estimated_lines={m_metrics.get('estimated_lines')}, total_chars={m_metrics.get('total_chars')}).\n"
                    "Tighten ONLY `practical_experience_paragraph` and `company_fit_value_paragraph` by trimming "
                    "~20-35 words total so `estimated_lines <= 45` and `total_chars <= 1950`, while preserving "
                    "every `[FACT-n]` citation tag before each sentence period and changing zero facts.\n"
                    f"Language MUST remain '{expected_lang}'. Return ONLY valid JSON."
                )
                condense_resp = active_router.invoke_role(
                    conn,
                    "drafter",
                    [
                        *repair_messages,
                        {"role": "assistant", "content": repair_resp.content},
                        {"role": "user", "content": condense_prompt},
                    ],
                    schema=DRAFT_SCHEMA,
                    schema_name="cover_letter_draft",
                    temperature=0.0,
                    pinned_model=resp.model_used,
                    allow_fallback=True,
                )
                attempts.extend(condense_resp.attempts)
                force_same_family = bool(force_same_family or condense_resp.same_family_degraded)
                condense_parsed, condense_viols = parse_and_validate_json(
                    condense_resp.content, DRAFT_SCHEMA
                )
                if condense_parsed is not None and not condense_viols:
                    parsed = condense_parsed
                    resp = condense_resp
                    slots, draft_payload, gate1 = _evaluate_parsed_draft(
                        parsed,
                        expected_lang=expected_lang,
                        posting_requests_salary=posting_requests_salary,
                        facts_map=facts_map,
                        spec=spec,
                    )
        else:
            gate1 = {
                "passed": False,
                "violation_count": len(gate1["violations"]) + len(repair_schema_viols),
                "violations": [
                    *gate1["violations"],
                    *(
                        {"code": "REPAIR_SCHEMA_INVALID", "slot": None, "message": msg}
                        for msg in repair_schema_viols
                    ),
                ],
                "metrics": gate1.get("metrics") or {},
            }

    return _finalize_draft_result(
        conn,
        job_id=job_id,
        language=str(draft_payload["language"]),
        posting_requests_salary=posting_requests_salary,
        slots=slots,
        gate1=gate1,
        missing_requirements=parsed.get("missing_requirements") or [],
        stage5_reqs=stage5_reqs,
        resp=resp,
        attempts=attempts,
        json_retry_used=json_retry_used,
        repair_retry_used=repair_retry_used,
        active_settings=active_settings,
        facts_map=facts_map,
        persist=persist,
        output_path=output_path,
        backup_path=backup_path,
        force_same_family=force_same_family,
        force_fallback=force_fallback,
    )


def repair_draft_with_feedback(
    conn: sqlite3.Connection,
    job: dict[str, Any],
    prior_draft: DraftLetterResult,
    critic_violations: Sequence[dict[str, Any]],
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
) -> DraftLetterResult:
    """Execute one targeted repair pass in draft_letter based on Gate 2 critic violations."""
    ctx = _resolve_draft_context(
        conn,
        job,
        settings=settings,
        confirmed_facts=confirmed_facts,
        facts_by_id=facts_by_id,
        template_spec=template_spec,
        eligibility_requirements=eligibility_requirements,
        facts_path=facts_path,
        template_md_path=template_md_path,
        rules_md_path=rules_md_path,
        settings_path=settings_path,
        language_override=prior_draft.language,
    )
    active_settings = ctx["active_settings"]
    facts_list = ctx["facts_list"]
    facts_map = ctx["facts_map"]
    spec = ctx["spec"]
    rules_text = ctx["rules_text"]
    job_id = ctx["job_id"]
    stage5_reqs = ctx["stage5_reqs"]
    posting_text = ctx["posting_text"]
    expected_lang = ctx["expected_lang"]
    posting_requests_salary = ctx["posting_requests_salary"]

    active_router = router or ModelRouter(models_path=models_path)
    base_messages = build_draft_messages(
        posting_text,
        facts_list,
        language=expected_lang,
        posting_requests_salary=posting_requests_salary,
        template_spec=spec,
        rules_text=rules_text,
        eligibility_requirements=stage5_reqs,
        current_date=current_date,
    )
    prior_json = json.dumps(
        {
            "language": prior_draft.language,
            "slots": prior_draft.slots,
            "missing_requirements": prior_draft.gaps,
        },
        ensure_ascii=False,
    )
    issue_lines = "\n".join(
        f"- [{v.get('category', 'violation')}] slot={v.get('slot') or 'body'} "
        f"quote={v.get('quote', '')!r}: {v.get('explanation', '')} "
        f"Fix: {v.get('repair_instruction', '')}"
        for v in critic_violations
    )
    repair_prompt = (
        "The independent Gate 2 Critic audited your cover letter draft and rejected it for these exact violations:\n"
        f"{issue_lines}\n\n"
        "Targeted repair rules:\n"
        "- Rewrite ONLY the problematic claims/sentences so EVERY statement is 100% strictly supported by its cited [FACT-n] text with zero exaggeration or invented details.\n"
        "- Preserve or tighten length so the entire letter still fits 1 A4 page (<= 2100 chars total, <= 45 lines target, hard cap 49) and respects EVERY Gate 1 slot character cap.\n"
        "- Keep [FACT-n] tags BEFORE the ending punctuation of EVERY sentence in opening_hook, academic_skill_bridge, practical_experience_paragraph, and company_fit_value_paragraph.\n"
        "- Remove any subtle AI clichés, banned hedging subjunctives/phrases, or unrequested salary mentions.\n"
        "- If a posting requirement cannot be proven strictly from confirmed facts, remove the unsupported claim from the letter and move it into missing_requirements.\n"
        f"- Language MUST remain '{expected_lang}'.\n"
        "Return ONLY the repaired JSON object strictly matching the schema."
    )
    repair_messages = [
        *base_messages,
        {"role": "assistant", "content": prior_json},
        {"role": "user", "content": repair_prompt},
    ]

    pinned = (
        prior_draft.model_used
        if prior_draft.model_used and prior_draft.model_used in active_router.config.specs
        else None
    )
    repair_resp = active_router.invoke_role(
        conn,
        "drafter",
        repair_messages,
        schema=DRAFT_SCHEMA,
        schema_name="cover_letter_draft",
        temperature=0.0,
        pinned_model=pinned,
        allow_fallback=True,
    )
    attempts = [*prior_draft.attempts, *repair_resp.attempts]
    repaired_parsed, repair_schema_viols = parse_and_validate_json(
        repair_resp.content, DRAFT_SCHEMA
    )
    if repaired_parsed is not None and not repair_schema_viols:
        slots, draft_payload, gate1 = _evaluate_parsed_draft(
            repaired_parsed,
            expected_lang=expected_lang,
            posting_requests_salary=posting_requests_salary,
            facts_map=facts_map,
            spec=spec,
        )
        final_lang = str(draft_payload["language"])
        final_missing = repaired_parsed.get("missing_requirements") or []
    else:
        slots = dict(prior_draft.slots)
        final_lang = expected_lang
        final_missing = prior_draft.gaps
        gate1 = {
            "passed": False,
            "violation_count": len(repair_schema_viols) or 1,
            "violations": [
                {"code": "CRITIC_REPAIR_SCHEMA_INVALID", "slot": None, "message": msg}
                for msg in (repair_schema_viols or ["Repaired draft failed JSON schema validation."])
            ],
            "metrics": prior_draft.gate1.get("metrics") or {},
        }

    return _finalize_draft_result(
        conn,
        job_id=job_id,
        language=final_lang,
        posting_requests_salary=posting_requests_salary,
        slots=slots,
        gate1=gate1,
        missing_requirements=final_missing,
        stage5_reqs=stage5_reqs,
        resp=repair_resp,
        attempts=attempts,
        json_retry_used=prior_draft.json_retry_used,
        repair_retry_used=True,
        active_settings=active_settings,
        facts_map=facts_map,
        persist=persist,
        output_path=output_path,
        backup_path=backup_path,
        force_same_family=prior_draft.same_family_degraded,
        force_approval=prior_draft.approval_required,
        force_fallback=prior_draft.fallback_used,
    )


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 6 cover letter drafter + Gate 1")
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
        result = draft_cover_letter(
            conn,
            dict(row),
            facts_path=args.facts_path,
            template_md_path=args.template_md,
            rules_md_path=args.rules_md,
            settings_path=args.settings_path,
            models_path=args.models_path,
            backup_path=args.backup_path,
        )
        print(
            json.dumps(
                {
                    "job_id": result.job_id,
                    "language": result.language,
                    "gate1_passed": result.gate1_passed,
                    "export_blocked": result.export_blocked,
                    "flag": result.flag,
                    "repair_retry_used": result.repair_retry_used,
                    "model_used": result.model_used,
                    "fallback_used": result.fallback_used,
                    "same_family_degraded": result.same_family_degraded,
                    "approval_required": result.approval_required,
                    "cited_fact_ids": result.cited_fact_ids,
                    "gaps": result.gaps,
                    "gate1": result.gate1,
                    "slots": result.slots,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0 if result.gate1_passed else 1
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
