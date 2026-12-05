"""Stage 5 eligibility verification against full unfiltered job postings and confirmed CV facts."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Sequence

if __package__:
    from .common.jsonutil import parse_and_validate_json
    from .common.ledger import (
        DEFAULT_BACKUP_PATH,
        DEFAULT_DB_PATH,
        DEFAULT_FRESHNESS_DAYS,
        DEFAULT_TIMEZONE,
        backup_ledger,
        connect,
        ensure_jobs_columns,
        expire_stale_jobs,
        rolling_cutoff_day,
    )
    from .common.models import (
        DEFAULT_MODELS_PATH,
        InvalidModelRequestError,
        ModelRouter,
        UpstreamUnavailableError,
    )
    from .common.textnorm import normalize_text, normalized_hash, scrub_contact_pii
    from .score_jobs import (
        DEFAULT_FACTS_PATH,
        DEFAULT_SETTINGS_PATH,
        load_confirmed_facts,
        load_settings,
        utc_now_iso,
    )
else:
    _SCRIPTS_DIR = Path(__file__).resolve().parent
    if str(_SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS_DIR))

    from common.jsonutil import parse_and_validate_json
    from common.ledger import (
        DEFAULT_BACKUP_PATH,
        DEFAULT_DB_PATH,
        DEFAULT_FRESHNESS_DAYS,
        DEFAULT_TIMEZONE,
        backup_ledger,
        connect,
        ensure_jobs_columns,
        expire_stale_jobs,
        rolling_cutoff_day,
    )
    from common.models import (
        DEFAULT_MODELS_PATH,
        InvalidModelRequestError,
        ModelRouter,
        UpstreamUnavailableError,
    )
    from common.textnorm import normalize_text, normalized_hash, scrub_contact_pii
    from score_jobs import (
        DEFAULT_FACTS_PATH,
        DEFAULT_SETTINGS_PATH,
        load_confirmed_facts,
        load_settings,
        utc_now_iso,
    )

logger = logging.getLogger(__name__)

MIN_QUOTE_CHARS: Final[int] = 10
MIN_QUOTE_WORDS: Final[int] = 2
NEGATION_WINDOW_CHARS: Final[int] = 40

NEGATION_MARKER_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:nicht|kein|keine|keinen|keiner|keines|keinem|ohne|weder|"
    r"not|no|never|without|neither|nor|optional|unnecessary|keinesfalls)\b",
    flags=re.IGNORECASE | re.UNICODE,
)

WAIVED_REQUIREMENT_CUE_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:erforderlich|notwendig|zwingend|nötig|vorausgesetzt|pflicht|muss|"
    r"benötigt|wünschenswert|kenntnisse|erfahrung|berufserfahrung|"
    r"required|needed|necessary|mandatory|expected|prerequisite|experience)\b",
    flags=re.IGNORECASE | re.UNICODE,
)

PROHIBITION_EXCLUSION_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:nicht\s+(?:möglich|zulässig|gestattet|vorgesehen|geeignet)|"
    r"not\s+(?:possible|eligible|permitted|allowed|offered)|"
    r"no\s+remote)\b",
    flags=re.IGNORECASE | re.UNICODE,
)

ELIGIBILITY_SCHEMA: Final[dict[str, Any]] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "eligibility_verdict": {
            "type": "string",
            "enum": ["ELIGIBLE", "INELIGIBLE", "UNCLEAR"],
        },
        "disqualifier_quote": {
            "type": ["string", "null"],
        },
        "reason": {
            "type": "string",
            "minLength": 1,
        },
        "requirements": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "requirement": {"type": "string", "minLength": 1},
                    "kind": {
                        "type": "string",
                        "enum": ["must_have", "nice_to_have", "constraint"],
                    },
                    "status": {
                        "type": "string",
                        "enum": ["met", "gap", "unclear"],
                    },
                    "fact_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                    },
                    "quote": {"type": ["string", "null"]},
                },
                "required": ["requirement", "kind", "status", "fact_ids", "quote"],
            },
        },
    },
    "required": [
        "eligibility_verdict",
        "disqualifier_quote",
        "reason",
        "requirements",
    ],
}


@dataclass(slots=True)
class EligibilityResult:
    """Result of Stage 5 eligibility verification for one job posting."""

    job_id: int | None
    verdict: str
    raw_verdict: str
    quote: str | None
    quote_hash: str | None
    quote_verified: bool
    negation_trap_triggered: bool
    downgrade_reason: str | None
    reason: str
    requirements: list[dict[str, Any]]
    fingerprint: str
    model_used: str
    primary_model: str
    fallback_used: bool
    same_family_degraded: bool
    approval_required: bool
    retry_used: bool
    attempts: list[dict[str, Any]]
    usage: dict[str, Any]


def compute_eligibility_fingerprint(
    posting_text: str,
    facts_version: int,
    facts_blob_hash: str,
) -> str:
    """Compute a deterministic Stage 5 fingerprint over full posting + confirmed facts state."""
    payload = f"{normalize_text(posting_text)}\n{int(facts_version)}\n{facts_blob_hash}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_full_posting_text(job: dict[str, Any]) -> str:
    """Combine full unfiltered job posting fields for Stage 5 analysis and quote matching."""
    parts: list[str] = []
    title = str(job.get("title") or "").strip()
    company = str(job.get("company") or "").strip()
    location = str(job.get("location") or "").strip()
    skills = str(job.get("skills") or "").strip()
    description = str(job.get("description") or "").strip()

    if title:
        parts.append(f"Title: {title}")
    if company:
        parts.append(f"Company: {company}")
    if location:
        parts.append(f"Location: {location}")
    if skills:
        parts.append(f"Skills: {skills}")
    if description:
        parts.append(description)
    return "\n\n".join(parts)


def format_scrubbed_facts_block(facts: Sequence[dict[str, Any]]) -> str:
    """Render confirmed candidate facts scrubbed of personal contact PII for LLM prompts."""
    lines: list[str] = []
    for fact in facts:
        fid = str(fact["id"]).strip()
        text = scrub_contact_pii(normalize_text(str(fact["text"])))
        lines.append(f"- [{fid}] {text}")
    return scrub_contact_pii("\n".join(lines))


def build_eligibility_messages(
    posting_text: str,
    confirmed_facts: Sequence[dict[str, Any]],
    settings: dict[str, Any],
) -> list[dict[str, str]]:
    """Build Stage 5 eligibility prompt messages using scrubbed confirmed facts only."""
    facts_block = format_scrubbed_facts_block(confirmed_facts)
    filters_cfg = settings.get("filters") or {}
    profile_cfg = settings.get("profile") or {}
    loc_cfg = filters_cfg.get("location") or {}
    emp_cfg = filters_cfg.get("employment") or {}
    lang_cfg = filters_cfg.get("languageCeiling") or {}
    constraints_summary = {
        "forbiddenEmployment": emp_cfg.get("forbidden", []),
        "excludeFulltimeUnlessStudentOrPartTime": bool(
            emp_cfg.get("excludeFulltimeUnlessStudentOrPartTime", False)
        ),
        "maxWeeklyHours": profile_cfg.get("maxHoursPerWeek", 40),
        "allowAnyOnsite": loc_cfg.get("allowAnyOnsite", True),
        "allowedCities": loc_cfg.get("onsiteHybridAllowedCities", []),
        "allowAnyRemote": loc_cfg.get("allowAnyRemote", True),
        "allowedRemoteCountries": loc_cfg.get("remoteAllowedCountries", []),
        "languageCeiling": lang_cfg if lang_cfg.get("enabled") else None,
        "studentStatus": profile_cfg.get("studentStatus") or None,
    }

    system_prompt = (
        "You are an exact, conservative job-eligibility verifier. "
        "Decide whether the candidate is ELIGIBLE, INELIGIBLE, or UNCLEAR based ONLY on "
        "the full job posting, the candidate constraints JSON, and the confirmed CV facts below.\n\n"
        "STRICT RULES:\n"
        "1. NEVER mark a posting ELIGIBLE when it lacks a substantive job description or concrete requirements "
        "(e.g., title/location-only stubs); output 'UNCLEAR' in that case. Also NEVER infer INELIGIBLE unless "
        "the posting explicitly states a hard disqualifier that directly contradicts the candidate's confirmed "
        "facts or constraints (for example: forbidden contract type, mandatory onsite location outside allowed cities "
        "when restricted, mandatory completed degree or credential explicitly absent from confirmed facts, "
        "mandatory language level strictly exceeding confirmed facts/ceiling, or incompatible employment hours).\n"
        "2. Watch carefully for NEGATED requirements! Phrases like 'keine Programmierkenntnisse erforderlich', "
        "'C1 Deutsch nicht zwingend nötig', 'ohne Berufserfahrung möglich', or 'no prior experience needed' "
        "are NOT disqualifiers — do NOT mark INELIGIBLE for negated requirements.\n"
        "3. If eligibility_verdict is 'INELIGIBLE', disqualifier_quote MUST be an EXACT verbatim substring "
        "copied character-for-character from the job posting proving the disqualifier.\n"
        "4. If eligibility_verdict is 'ELIGIBLE', disqualifier_quote MUST be null.\n"
        "5. If uncertain, ambiguous, or missing substantive job description/requirements, output 'UNCLEAR' and set disqualifier_quote to null.\n"
        "6. Cite ONLY existing [FACT-n] IDs in requirements[].fact_ids; use [] when no confirmed fact supports a requirement.\n"
        "7. Return strictly valid JSON matching the required schema with no extra commentary."
    )

    user_prompt = (
        "Candidate constraints:\n"
        f"{json.dumps(constraints_summary, ensure_ascii=False)}\n\n"
        "Confirmed CV facts (PII-scrubbed):\n"
        f"{facts_block}\n\n"
        "Full unfiltered job posting:\n"
        f"{posting_text}"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _clean_quote(raw_quote: Any) -> str:
    if not isinstance(raw_quote, str):
        return ""
    cleaned = raw_quote.strip()
    if len(cleaned) >= 2 and (
        (cleaned[0] == '"' and cleaned[-1] == '"')
        or (cleaned[0] == "'" and cleaned[-1] == "'")
        or (cleaned[0] == "„" and cleaned[-1] == "“")
        or (cleaned[0] == "«" and cleaned[-1] == "»")
    ):
        cleaned = cleaned[1:-1].strip()
    return cleaned


_CLAUSE_ABBREV_PREFIX_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)\b(?:z|u|d|b|m|dr|prof|ca|etc|bzw|ggf|inkl|mind|evtl|nr|st|vgl|sog)\s*$"
)
_CLAUSE_BREAK_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:[;•|—]|\s+[-–/]\s+|:\s+|,\s+(?:aber|sondern|jedoch|allerdings|but|however)\b|(?<!\d)\.(?!\d)|[!?])",
    flags=re.IGNORECASE,
)


def _find_clause_bounds(segment: str) -> list[tuple[int, int]]:
    bounds: list[tuple[int, int]] = []
    for m in _CLAUSE_BREAK_RE.finditer(segment):
        tok = m.group(0)
        if tok == ".":
            after = segment[m.end() : m.end() + 1]
            if after and not after.isspace():
                continue
            prefix = segment[max(0, m.start() - 8) : m.start()]
            if _CLAUSE_ABBREV_PREFIX_RE.search(prefix):
                continue
        bounds.append((m.start(), m.end()))
    return bounds


def _detect_negation_trap(
    norm_posting: str,
    match_start: int,
    match_end: int,
    *,
    clause_limit_chars: int = 160,
) -> bool:
    """Check quote + enclosing sentence/clause boundaries for negated-requirement traps."""
    left_raw_start = max(0, match_start - clause_limit_chars)
    left_raw = norm_posting[left_raw_start:match_start]
    left_bounds = _find_clause_bounds(left_raw)
    left_clause = left_raw[left_bounds[-1][1] :] if left_bounds else left_raw
    if len(left_clause) > 120:
        left_clause = left_clause[-120:]

    right_raw_end = min(len(norm_posting), match_end + 100)
    right_raw = norm_posting[match_end:right_raw_end]
    right_bounds = _find_clause_bounds(right_raw)
    if right_bounds:
        right_raw = right_raw[: right_bounds[0][0]]
    comma_idx = right_raw.find(", ")
    if comma_idx != -1:
        after_comma = right_raw[comma_idx + 2 :]
        if not re.match(
            r"(?i)(?:nicht|kein\w*|ohne|not|no\b|optional\w*|unnecessary)\b",
            after_comma,
        ):
            right_raw = right_raw[:comma_idx]

    window = f"{left_clause}{norm_posting[match_start:match_end]}{right_raw}"

    if not NEGATION_MARKER_RE.search(window):
        return False

    # Allow genuine non-negated-requirement prohibitions like "Teilzeit leider nicht möglich"
    # only when no waived-requirement cue is present in the same enclosing clause.
    if PROHIBITION_EXCLUSION_RE.search(window) and not WAIVED_REQUIREMENT_CUE_RE.search(window):
        return False

    return True


_HEADER_ONLY_META_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:Title|Company|Skills)\s*:\s*.*$",
    re.IGNORECASE,
)
_DESC_PREFIX_META_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:Location|Employment)\s*:\s*.*$",
    re.IGNORECASE,
)


def _substantive_posting_body(posting_text: str) -> str:
    """Return normalized posting body after removing short metadata header lines."""
    lines: list[str] = []
    for raw_line in posting_text.splitlines():
        stripped = normalize_text(raw_line)
        if not stripped or _HEADER_ONLY_META_RE.match(stripped):
            continue
        # ingest_jobs.py flattens "Location: ... \n Employment: ... \n <desc>" onto one line,
        # so only discard short metadata-only Location/Employment lines, not real body lines.
        if _DESC_PREFIX_META_RE.match(stripped) and len(stripped) < 120:
            continue
        lines.append(stripped)
    return "\n".join(lines).strip()


def verify_eligibility_decision(
    parsed: dict[str, Any],
    posting_text: str,
    confirmed_fact_ids: set[str],
) -> dict[str, Any]:
    """Enforce Stage 5 post-LLM grounding, quote verification, and negation-trap rules."""
    raw_verdict = str(parsed.get("eligibility_verdict") or "UNCLEAR").upper()
    reason = str(parsed.get("reason") or "").strip() or "No rationale provided."
    raw_quote = _clean_quote(parsed.get("disqualifier_quote"))

    sanitized_reqs: list[dict[str, Any]] = []
    for item in parsed.get("requirements") or []:
        if not isinstance(item, dict):
            continue
        fids = [
            fid for fid in (item.get("fact_ids") or [])
            if isinstance(fid, str) and fid in confirmed_fact_ids
        ]
        status = str(item.get("status") or "unclear")
        if (item.get("fact_ids") or []) and not fids and status == "met":
            status = "unclear"
        sanitized_reqs.append(
            {
                "requirement": str(item.get("requirement") or "").strip(),
                "kind": str(item.get("kind") or "must_have"),
                "status": status,
                "fact_ids": fids,
                "quote": _clean_quote(item.get("quote")) or None,
            }
        )

    norm_posting = normalize_text(posting_text)

    if raw_verdict == "ELIGIBLE":
        if raw_quote:
            return {
                "verdict": "UNCLEAR",
                "raw_verdict": raw_verdict,
                "quote": None,
                "quote_hash": None,
                "quote_verified": False,
                "negation_trap_triggered": False,
                "downgrade_reason": "ELIGIBLE verdict unexpectedly included a disqualifier_quote",
                "reason": f"{reason} [Downgraded to UNCLEAR: ELIGIBLE output included a disqualifier quote.]",
                "requirements": sanitized_reqs,
            }
        substantive_body = _substantive_posting_body(posting_text)
        if len(substantive_body) < 80 or (not sanitized_reqs and len(substantive_body) < 95):
            return {
                "verdict": "UNCLEAR",
                "raw_verdict": raw_verdict,
                "quote": None,
                "quote_hash": None,
                "quote_verified": False,
                "negation_trap_triggered": False,
                "downgrade_reason": "ELIGIBLE verdict lacked substantive job description or requirements",
                "reason": (
                    f"{reason} [Downgraded to UNCLEAR: posting text lacks substantive job "
                    "description or requirements to confirm eligibility.]"
                ),
                "requirements": sanitized_reqs,
            }
        return {
            "verdict": "ELIGIBLE",
            "raw_verdict": raw_verdict,
            "quote": None,
            "quote_hash": None,
            "quote_verified": True,
            "negation_trap_triggered": False,
            "downgrade_reason": None,
            "reason": reason,
            "requirements": sanitized_reqs,
        }

    if raw_verdict == "UNCLEAR":
        return {
            "verdict": "UNCLEAR",
            "raw_verdict": raw_verdict,
            "quote": None,
            "quote_hash": None,
            "quote_verified": False,
            "negation_trap_triggered": False,
            "downgrade_reason": None,
            "reason": reason,
            "requirements": sanitized_reqs,
        }

    # raw_verdict == "INELIGIBLE"
    if not raw_quote:
        return {
            "verdict": "UNCLEAR",
            "raw_verdict": raw_verdict,
            "quote": None,
            "quote_hash": None,
            "quote_verified": False,
            "negation_trap_triggered": False,
            "downgrade_reason": "INELIGIBLE without a verbatim disqualifier_quote",
            "reason": f"{reason} [Downgraded to UNCLEAR: missing disqualifier quote.]",
            "requirements": sanitized_reqs,
        }

    norm_quote = normalize_text(raw_quote)
    if len(norm_quote) < MIN_QUOTE_CHARS or len(norm_quote.split()) < MIN_QUOTE_WORDS:
        return {
            "verdict": "UNCLEAR",
            "raw_verdict": raw_verdict,
            "quote": None,
            "quote_hash": None,
            "quote_verified": False,
            "negation_trap_triggered": False,
            "downgrade_reason": (
                f"Disqualifier quote too short ({len(norm_quote)} chars, "
                f"{len(norm_quote.split())} words) for reliable negation verification"
            ),
            "reason": f"{reason} [Downgraded to UNCLEAR: disqualifier quote too short.]",
            "requirements": sanitized_reqs,
        }

    match_idx = norm_posting.find(norm_quote)
    if match_idx == -1:
        return {
            "verdict": "UNCLEAR",
            "raw_verdict": raw_verdict,
            "quote": None,
            "quote_hash": None,
            "quote_verified": False,
            "negation_trap_triggered": False,
            "downgrade_reason": "Disqualifier quote is not a normalized verbatim substring of the posting",
            "reason": f"{reason} [Downgraded to UNCLEAR: disqualifier quote not found verbatim in posting.]",
            "requirements": sanitized_reqs,
        }

    if _detect_negation_trap(norm_posting, match_idx, match_idx + len(norm_quote)):
        return {
            "verdict": "UNCLEAR",
            "raw_verdict": raw_verdict,
            "quote": None,
            "quote_hash": None,
            "quote_verified": False,
            "negation_trap_triggered": True,
            "downgrade_reason": "Negation marker detected in enclosing clause around disqualifier quote",
            "reason": f"{reason} [Downgraded to UNCLEAR: negation marker detected near quote.]",
            "requirements": sanitized_reqs,
        }

    return {
        "verdict": "INELIGIBLE",
        "raw_verdict": raw_verdict,
        "quote": norm_quote,
        "quote_hash": normalized_hash(norm_quote),
        "quote_verified": True,
        "negation_trap_triggered": False,
        "downgrade_reason": None,
        "reason": reason,
        "requirements": sanitized_reqs,
    }


def _extract_invalid_fact_ids(
    parsed: dict[str, Any],
    confirmed_fact_ids: set[str],
) -> list[str]:
    bad: list[str] = []
    for item in parsed.get("requirements") or []:
        if not isinstance(item, dict):
            continue
        for fid in item.get("fact_ids") or []:
            if isinstance(fid, str) and fid not in confirmed_fact_ids and fid not in bad:
                bad.append(fid)
    return bad


def _record_ai_pass(conn: sqlite3.Connection) -> None:
    today = utc_now_iso()[:10]
    with conn:
        conn.execute(
            """
            INSERT INTO daily_spend (utc_date, spend_usd, llm_calls, retrieval_calls, ai_passes)
            VALUES (?, 0.0, 0, 0, 1)
            ON CONFLICT(utc_date) DO UPDATE SET
                ai_passes = ai_passes + 1
            """,
            (today,),
        )


def persist_eligibility_result(
    conn: sqlite3.Connection,
    job_id: int,
    result: EligibilityResult,
    *,
    backup_path: Path | None = DEFAULT_BACKUP_PATH,
) -> None:
    """Persist Stage 5 eligibility result to SQLite and refresh atomic backup."""
    rank_row = conn.execute(
        "SELECT chunk_count, rank_attempts FROM rank_state WHERE job_id = ?",
        (job_id,),
    ).fetchone()
    if rank_row is not None:
        chunk_count = max(1, int(rank_row["chunk_count"]))
        rank_attempts = max(0, int(rank_row["rank_attempts"]))
    else:
        cnt_row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM job_chunks WHERE job_id = ?",
            (job_id,),
        ).fetchone()
        chunk_count = max(1, int(cnt_row["cnt"]) if cnt_row else 1)
        rank_attempts = 0

    payload_meta = {
        "reason": result.reason,
        "raw_verdict": result.raw_verdict,
        "downgrade_reason": result.downgrade_reason,
        "negation_trap_triggered": result.negation_trap_triggered,
        "quote_verified": result.quote_verified,
        "model_used": result.model_used,
        "primary_model": result.primary_model,
        "fallback_used": result.fallback_used,
        "same_family_degraded": result.same_family_degraded,
        "approval_required": result.approval_required,
        "retry_used": result.retry_used,
        "requirements": result.requirements,
    }
    now_iso = utc_now_iso()

    with conn:
        conn.execute(
            """
            INSERT INTO eligibility (
                job_id, verdict, quote, quote_hash, requirements_json,
                fingerprint, chunk_count, rank_attempts, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(job_id) DO UPDATE SET
                verdict = excluded.verdict,
                quote = excluded.quote,
                quote_hash = excluded.quote_hash,
                requirements_json = excluded.requirements_json,
                fingerprint = excluded.fingerprint,
                chunk_count = excluded.chunk_count,
                rank_attempts = excluded.rank_attempts,
                updated_at = excluded.updated_at
            """,
            (
                job_id,
                result.verdict,
                result.quote,
                result.quote_hash,
                json.dumps(payload_meta, ensure_ascii=False),
                result.fingerprint,
                chunk_count,
                rank_attempts,
                now_iso,
            ),
        )
    if backup_path is not None:
        backup_ledger(conn, backup_path=backup_path)


def analyze_job_eligibility(
    conn: sqlite3.Connection,
    job: dict[str, Any],
    *,
    router: ModelRouter | None = None,
    settings: dict[str, Any] | None = None,
    confirmed_facts: Sequence[dict[str, Any]] | None = None,
    facts_version: int | None = None,
    facts_path: Path = DEFAULT_FACTS_PATH,
    settings_path: Path = DEFAULT_SETTINGS_PATH,
    models_path: Path = DEFAULT_MODELS_PATH,
    persist: bool = True,
    backup_path: Path | None = DEFAULT_BACKUP_PATH,
    record_ai_pass: bool = True,
) -> EligibilityResult:
    """Run Stage 5 eligibility check on a full unfiltered job posting with strict grounding."""
    active_settings = settings if settings is not None else load_settings(settings_path)
    if confirmed_facts is None or facts_version is None:
        loaded_ver, loaded_facts = load_confirmed_facts(conn, facts_path=facts_path)
        facts_ver = facts_version if facts_version is not None else loaded_ver
        facts_list = list(confirmed_facts) if confirmed_facts is not None else loaded_facts
    else:
        facts_ver = int(facts_version)
        facts_list = list(confirmed_facts)

    meta_row = conn.execute(
        "SELECT facts_blob_hash FROM facts_meta WHERE id = 1"
    ).fetchone()
    facts_blob_hash = (
        str(meta_row["facts_blob_hash"])
        if meta_row and meta_row["facts_blob_hash"]
        else hashlib.sha256(
            json.dumps(facts_list, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
    )

    posting_text = build_full_posting_text(job)
    fingerprint = compute_eligibility_fingerprint(posting_text, facts_ver, facts_blob_hash)
    confirmed_fact_ids = {str(f["id"]) for f in facts_list}

    active_router = router or ModelRouter(models_path=models_path)
    messages = build_eligibility_messages(posting_text, facts_list, active_settings)

    completion = active_router.complete_json(
        conn,
        "analyzer",
        messages,
        schema=ELIGIBILITY_SCHEMA,
        schema_name="eligibility_decision",
        temperature=0.0,
        allow_semantic_retry=True,
    )
    resp = completion.response
    parsed = completion.parsed
    retry_used = completion.retry_used
    attempts = list(resp.attempts)
    initial_same_family = bool(resp.same_family_degraded)
    initial_fallback = bool(resp.fallback_used or (resp.model_used != resp.primary_model))
    same_family_degraded = initial_same_family
    fallback_used = initial_fallback

    # Prefer the same model for FACT-ID repair coherence, while allowing congestion failover.
    if parsed is not None:
        bad_fids = _extract_invalid_fact_ids(parsed, confirmed_fact_ids)
        if bad_fids and not retry_used:
            repair_prompt = (
                "Your JSON response cited unknown or unconfirmed FACT ID(s): "
                f"{', '.join(bad_fids)}. Cite ONLY confirmed [FACT-n] IDs from the prompt "
                "(or use [] when no confirmed fact supports a requirement). "
                "Return valid JSON strictly matching the schema."
            )
            retry_messages = [
                *messages,
                {"role": "assistant", "content": resp.content},
                {"role": "user", "content": repair_prompt},
            ]
            retry_resp = active_router.invoke_role(
                conn,
                "analyzer",
                retry_messages,
                schema=ELIGIBILITY_SCHEMA,
                schema_name="eligibility_decision",
                temperature=0.0,
                pinned_model=resp.model_used,
                allow_fallback=True,
            )
            retry_used = True
            attempts.extend(retry_resp.attempts)
            same_family_degraded = bool(initial_same_family or retry_resp.same_family_degraded)
            fallback_used = bool(
                initial_fallback
                or retry_resp.fallback_used
                or (retry_resp.model_used != retry_resp.primary_model)
            )
            retry_parsed, retry_viols = parse_and_validate_json(retry_resp.content, ELIGIBILITY_SCHEMA)
            if retry_parsed is not None and not retry_viols:
                parsed = retry_parsed
                resp = retry_resp

    if parsed is None:
        verified = {
            "verdict": "UNCLEAR",
            "raw_verdict": "INVALID_JSON",
            "quote": None,
            "quote_hash": None,
            "quote_verified": False,
            "negation_trap_triggered": False,
            "downgrade_reason": f"Analyzer failed JSON/schema validation: {completion.violations[:3]}",
            "reason": "Analyzer output could not be validated; flagged UNCLEAR for manual check.",
            "requirements": [],
        }
    else:
        verified = verify_eligibility_decision(parsed, posting_text, confirmed_fact_ids)

    raw_job_id = job.get("id")
    job_id = int(raw_job_id) if raw_job_id is not None else None
    approval_required = bool(
        same_family_degraded
        or str(active_settings.get("mode", "approval")).lower() == "approval"
    )

    result = EligibilityResult(
        job_id=job_id,
        verdict=str(verified["verdict"]),
        raw_verdict=str(verified["raw_verdict"]),
        quote=verified["quote"],
        quote_hash=verified["quote_hash"],
        quote_verified=bool(verified["quote_verified"]),
        negation_trap_triggered=bool(verified["negation_trap_triggered"]),
        downgrade_reason=verified["downgrade_reason"],
        reason=str(verified["reason"]),
        requirements=list(verified["requirements"]),
        fingerprint=fingerprint,
        model_used=resp.model_used,
        primary_model=resp.primary_model,
        fallback_used=fallback_used,
        same_family_degraded=same_family_degraded,
        approval_required=approval_required,
        retry_used=retry_used,
        attempts=attempts,
        usage=resp.usage,
    )

    if record_ai_pass:
        _record_ai_pass(conn)

    if persist and job_id is not None:
        persist_eligibility_result(conn, job_id, result, backup_path=backup_path)

    return result


def _resolve_optional_int_cap(raw_value: Any) -> int | None:
    """Interpret <=0 or None integer cap config values as uncapped (None)."""
    if raw_value is None:
        return None
    parsed = int(raw_value)
    return None if parsed <= 0 else parsed


def _resolve_optional_float_cap(raw_value: Any) -> float | None:
    """Interpret <=0 or None float cap config values as uncapped (None)."""
    if raw_value is None:
        return None
    parsed = float(raw_value)
    return None if parsed <= 0.0 else parsed


def run_eligibility_batch(
    *,
    db_path: Path = DEFAULT_DB_PATH,
    backup_path: Path | None = DEFAULT_BACKUP_PATH,
    facts_path: Path = DEFAULT_FACTS_PATH,
    settings_path: Path = DEFAULT_SETTINGS_PATH,
    models_path: Path = DEFAULT_MODELS_PATH,
    tiers: Sequence[str] = ("A", "B", "C"),
    limit: int | None = None,
    force: bool = False,
    router: ModelRouter | None = None,
) -> dict[str, Any]:
    """Run Stage 5 eligibility checks across ranked open jobs within optional daily caps."""
    settings = load_settings(settings_path)
    daily_ai_cap = _resolve_optional_int_cap(settings.get("dailyAiPassCap", 25))
    daily_cost_cap = _resolve_optional_float_cap(settings.get("dailyCostCapUsd", 1.50))

    conn = connect(db_path=db_path)
    try:
        ensure_jobs_columns(conn)
        freshness_cfg = settings.get("freshness", {}) or {}
        max_age_days = int(freshness_cfg.get("maxAgeDays", DEFAULT_FRESHNESS_DAYS))
        tz_name = str(freshness_cfg.get("timezone", DEFAULT_TIMEZONE))
        cutoff_day = rolling_cutoff_day(max_age_days=max_age_days, tz_name=tz_name)
        expire_stale_jobs(conn, cutoff_day=cutoff_day)

        facts_ver, facts_list = load_confirmed_facts(conn, facts_path=facts_path)
        meta_row = conn.execute(
            "SELECT facts_blob_hash FROM facts_meta WHERE id = 1"
        ).fetchone()
        facts_blob_hash = (
            str(meta_row["facts_blob_hash"])
            if meta_row and meta_row["facts_blob_hash"]
            else hashlib.sha256(
                json.dumps(facts_list, sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest()
        )

        today = utc_now_iso()[:10]
        spend_row = conn.execute(
            "SELECT ai_passes, spend_usd FROM daily_spend WHERE utc_date = ?",
            (today,),
        ).fetchone()
        used_passes = int(spend_row["ai_passes"]) if spend_row else 0
        used_spend = float(spend_row["spend_usd"]) if spend_row else 0.0

        placeholders = ", ".join("?" for _ in tiers)
        rows = conn.execute(
            f"""
            SELECT j.id, j.company, j.title, j.description, j.skills,
                   j.posted_day, j.first_seen_at,
                   rs.tier, rs.score, e.fingerprint AS existing_fp
            FROM jobs j
            JOIN rank_state rs ON rs.job_id = j.id
            LEFT JOIN eligibility e ON e.job_id = j.id
            WHERE j.closed_at IS NULL
              AND (j.posted_day IS NULL OR j.posted_day = '' OR j.posted_day >= ?)
              AND rs.tier IN ({placeholders})
            ORDER BY CASE WHEN COALESCE(j.posted_day, '') != '' THEN 0 ELSE 1 END ASC,
                     j.posted_day DESC,
                     CASE rs.tier WHEN 'A' THEN 0 WHEN 'B' THEN 1 ELSE 2 END,
                     COALESCE(rs.score, 0.0) DESC,
                     j.first_seen_at ASC,
                     j.id ASC
            """,
            (cutoff_day, *tiers),
        ).fetchall()

        active_router = router or ModelRouter(models_path=models_path)
        if router is None:
            active_router.reset_cycle_health()

        processed: list[dict[str, Any]] = []
        failed_jobs: list[dict[str, Any]] = []
        skipped_cached = 0
        stopped_cap_reason: str | None = None
        upstream_unavailable = False

        for row in rows:
            if limit is not None and len(processed) >= limit:
                break
            if daily_cost_cap is not None and used_spend >= daily_cost_cap:
                stopped_cap_reason = f"dailyCostCapUsd reached ({used_spend:.4f} >= {daily_cost_cap:.2f})"
                break
            if daily_ai_cap is not None and used_passes >= daily_ai_cap:
                stopped_cap_reason = f"dailyAiPassCap reached ({used_passes} >= {daily_ai_cap})"
                break

            job_dict = dict(row)
            posting_text = build_full_posting_text(job_dict)
            fp = compute_eligibility_fingerprint(posting_text, facts_ver, facts_blob_hash)
            if not force and row["existing_fp"] == fp:
                skipped_cached += 1
                continue

            try:
                res = analyze_job_eligibility(
                    conn,
                    job_dict,
                    router=active_router,
                    settings=settings,
                    confirmed_facts=facts_list,
                    facts_version=facts_ver,
                    backup_path=None,  # batch commits backup once at end
                    persist=True,
                    record_ai_pass=True,
                )
            except InvalidModelRequestError as exc:
                logger.warning(
                    "Stage 5 skipped job_id=%s due to invalid model request: %s",
                    job_dict.get("id"),
                    exc,
                )
                failed_jobs.append(
                    {
                        "job_id": job_dict.get("id"),
                        "title": job_dict.get("title"),
                        "company": job_dict.get("company"),
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )
                continue
            except UpstreamUnavailableError as exc:
                logger.warning(
                    "Stage 5 pausing batch at job_id=%s after upstream congestion exhausted: %s",
                    job_dict.get("id"),
                    exc,
                )
                stopped_cap_reason = f"upstream_unavailable: {exc}"
                upstream_unavailable = True
                break

            used_passes += 1
            processed.append(
                {
                    "job_id": res.job_id,
                    "title": job_dict.get("title"),
                    "company": job_dict.get("company"),
                    "tier": job_dict.get("tier"),
                    "verdict": res.verdict,
                    "raw_verdict": res.raw_verdict,
                    "reason": res.reason,
                    "quote": res.quote,
                    "model_used": res.model_used,
                    "fallback_used": res.fallback_used,
                    "same_family_degraded": res.same_family_degraded,
                    "downgrade_reason": res.downgrade_reason,
                }
            )

        if processed and backup_path is not None:
            backup_ledger(conn, backup_path=backup_path)

        return {
            "processed_count": len(processed),
            "failed_count": len(failed_jobs),
            "skipped_cached": skipped_cached,
            "stopped_reason": stopped_cap_reason,
            "upstream_unavailable": upstream_unavailable,
            "results": processed,
            "failed_jobs": failed_jobs,
        }
    finally:
        conn.close()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 5 job eligibility verification")
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--backup-path", type=Path, default=DEFAULT_BACKUP_PATH)
    parser.add_argument("--facts-path", type=Path, default=DEFAULT_FACTS_PATH)
    parser.add_argument("--settings-path", type=Path, default=DEFAULT_SETTINGS_PATH)
    parser.add_argument("--models-path", type=Path, default=DEFAULT_MODELS_PATH)
    parser.add_argument("--tiers", nargs="+", default=["A", "B", "C"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _parse_args(argv)
    summary = run_eligibility_batch(
        db_path=args.db_path,
        backup_path=args.backup_path,
        facts_path=args.facts_path,
        settings_path=args.settings_path,
        models_path=args.models_path,
        tiers=args.tiers,
        limit=args.limit,
        force=args.force,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
