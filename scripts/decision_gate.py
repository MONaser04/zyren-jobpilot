"""Stage 1 AI Decision Gate using Google gemini-decision-1 (strictly zero fallback)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

import httpx

if __package__:
    from .common.decisions import (
        DEFAULT_DECISION_ENDPOINT,
        FIXED_DECISION_MODEL,
        ChoiceAnswer,
        DecisionResponse,
        GoogleDecisionClient,
        NoulAnswer,
    )
    from .common.filters import evaluate_hard_filters
    from .common.ledger import DEFAULT_DB_PATH, backup_ledger, connect, init_schema
    from .common.models import UpstreamUnavailableError
    from .common.ratelimit import (
        GOOGLE_DEFAULT_DAILY_REQUEST_CAP,
        GoogleAuthError,
        GoogleDailyCapReachedError,
        GoogleLimiter,
        GoogleQuotaError,
    )
    from .common.textnorm import normalize_text, normalized_hash
else:
    _SCRIPTS_DIR = Path(__file__).resolve().parent
    if str(_SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS_DIR))

    from common.decisions import (  # noqa: E402
        DEFAULT_DECISION_ENDPOINT,
        FIXED_DECISION_MODEL,
        ChoiceAnswer,
        DecisionResponse,
        GoogleDecisionClient,
        NoulAnswer,
    )
    from common.filters import evaluate_hard_filters  # noqa: E402
    from common.ledger import DEFAULT_DB_PATH, backup_ledger, connect, init_schema  # noqa: E402
    from common.models import UpstreamUnavailableError  # noqa: E402
    from common.ratelimit import (  # noqa: E402
        GOOGLE_DEFAULT_DAILY_REQUEST_CAP,
        GoogleAuthError,
        GoogleDailyCapReachedError,
        GoogleLimiter,
        GoogleQuotaError,
    )
    from common.textnorm import normalize_text, normalized_hash  # noqa: E402

DEFAULT_SETTINGS_PATH: Final[Path] = Path("/workspace/config/settings.json")


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def load_settings(settings_path: Path = DEFAULT_SETTINGS_PATH) -> dict[str, Any]:
    """Load settings JSON dictionary from disk."""
    return json.loads(Path(settings_path).read_text(encoding="utf-8"))

DECISION_GATE_VERSION: Final[str] = "decision-gate:v1"
DEFAULT_MAX_DESCRIPTION_CHARS: Final[int] = 2500
MIN_SUBSTANTIVE_DESCRIPTION_CHARS: Final[int] = 80
_CONSTRAINT_SENTENCE_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(deutsch|german|englisch|english|sprache|language|cefr|[abc][12]|muttersprach|native|"
    r"verhandlungssicher|fluent|stund|woche|hours?|h/w|hrs|remote|homeoffice|hybrid|vor\s+ort|"
    r"onsite|standort|location|city|stud|immatrikul|werkstudent|hiwi|"
    r"minijob|teilzeit|vollzeit|part-?time|full-?time|freelanc|freiberuf|contractor|"
    r"abschl|degree|bachelor|master)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class DecisionGateConfig:
    """Resolved Stage 1 gemini-decision-1 screening configuration."""

    enabled: bool = True
    model: str = FIXED_DECISION_MODEL
    endpoint: str = DEFAULT_DECISION_ENDPOINT
    no_fallback: bool = True
    requests_per_minute: float = 180.0
    tokens_per_minute: float | None = 46000.0
    daily_request_cap: int = GOOGLE_DEFAULT_DAILY_REQUEST_CAP
    concurrency: int = 6
    max_description_chars: int = DEFAULT_MAX_DESCRIPTION_CHARS
    min_substantive_chars: int = MIN_SUBSTANTIVE_DESCRIPTION_CHARS
    ineligible_prob_threshold: float = 0.75
    min_confidence_for_reject: float = 0.85
    eligible_min_noul: float = 0.65
    overall_ineligible_min_prob: float = 0.85
    timeout_s: float = 30.0
    max_retries: int = 5
    max_retry_delay_s: float = 65.0


def resolve_decision_gate_config(settings: dict[str, Any] | None = None) -> DecisionGateConfig:
    """Parse decisionGate section from settings with safe zero-fallback defaults."""
    raw = (settings or {}).get("decisionGate") or {}
    if not isinstance(raw, dict):
        raw = {}
    raw_tpm = raw.get("tokensPerMinute", 46000.0)
    eff_tpm = float(raw_tpm) if raw_tpm is not None and float(raw_tpm) > 0 else None
    return DecisionGateConfig(
        enabled=bool(raw.get("enabled", True)),
        model=str(raw.get("model") or FIXED_DECISION_MODEL),
        endpoint=str(raw.get("endpoint") or DEFAULT_DECISION_ENDPOINT),
        no_fallback=bool(raw.get("noFallback", True)),
        requests_per_minute=max(1.0, float(raw.get("requestsPerMinute", 180.0))),
        tokens_per_minute=eff_tpm,
        daily_request_cap=max(1, int(raw.get("dailyRequestCap", GOOGLE_DEFAULT_DAILY_REQUEST_CAP))),
        concurrency=max(1, min(16, int(raw.get("concurrency", 6)))),
        max_description_chars=max(1000, int(raw.get("maxDescriptionChars", DEFAULT_MAX_DESCRIPTION_CHARS))),
        min_substantive_chars=max(20, int(raw.get("minSubstantiveChars", MIN_SUBSTANTIVE_DESCRIPTION_CHARS))),
        ineligible_prob_threshold=max(0.5, min(0.99, float(raw.get("ineligibleProbThreshold", 0.75)))),
        min_confidence_for_reject=max(0.5, min(0.99, float(raw.get("minConfidenceForAutoReject", 0.85)))),
        eligible_min_noul=max(0.5, min(0.95, float(raw.get("eligibleMinNoul", 0.65)))),
        overall_ineligible_min_prob=max(0.5, min(0.99, float(raw.get("overallIneligibleMinProb", 0.85)))),
        timeout_s=max(5.0, float(raw.get("timeoutSeconds", 30.0))),
        max_retries=max(0, int(raw.get("maxRetries", 5))),
        max_retry_delay_s=max(5.0, float(raw.get("maxRetryDelaySeconds", 65.0))),
    )


def build_candidate_constraint_summary(settings: dict[str, Any]) -> str:
    """Render concise deterministic candidate hard-constraint block from settings.json."""
    profile = settings.get("profile") or {}
    filters = settings.get("filters") or {}
    lang_prof = profile.get("languageCeiling") or {}
    lang_filt = filters.get("languageCeiling") or {}
    loc_filt = filters.get("location") or {}
    emp_filt = filters.get("employment") or {}
    stu_filt = filters.get("studentStatus") or {}

    max_hours = int(profile.get("maxHoursPerWeek") or 40)
    exclude_ft = bool(emp_filt.get("excludeFulltimeUnlessStudentOrPartTime", False))
    p1 = ", ".join(str(x) for x in (emp_filt.get("priority1") or []))
    p2 = ", ".join(str(x) for x in (emp_filt.get("priority2") or []))
    preferred_types = ", ".join(x for x in (p1, p2) if x) or "Full-time, Part-time, Student/Entry roles"
    forbidden_emp = ", ".join(
        str(x) for x in (emp_filt.get("forbidden") or ["Freelance", "Freiberuflich", "B2B", "Contractor"])
    )

    cities = ", ".join(str(c) for c in (loc_filt.get("onsiteHybridAllowedCities") or []))
    postal_range = loc_filt.get("onsiteHybridPostalRange") or []
    allow_any_onsite = bool(loc_filt.get("allowAnyOnsite", not bool(cities)))
    remote_countries = ", ".join(str(c) for c in (loc_filt.get("remoteAllowedCountries") or []))
    allow_any_remote = bool(loc_filt.get("allowAnyRemote", not bool(remote_countries)))

    onsite_desc = "Any onsite/hybrid city" if allow_any_onsite else (
        f"Onsite/Hybrid ONLY in {cities}" + (f" ({postal_range[0]}-{postal_range[1]})" if len(postal_range) == 2 else "")
    )
    remote_desc = "Any remote region" if allow_any_remote else f"Remote ONLY in {remote_countries}"

    lang_enabled = bool(lang_filt.get("enabled", lang_prof.get("enabled", False)))
    max_cefr = str(lang_filt.get("maxCefr") or lang_prof.get("maxCefr") or "C2")
    checked_langs = ", ".join(str(x) for x in (lang_filt.get("checkedLanguages") or lang_prof.get("checkedLanguages") or []))
    exempt_langs = ", ".join(str(x) for x in (lang_filt.get("exemptLanguages") or lang_prof.get("exemptLanguages") or []))
    if lang_enabled and max_cefr.upper() != "C2":
        lang_desc = (
            f"Max CEFR {max_cefr} for [{checked_langs or 'checked languages'}]"
            + (f" (exempt/native: {exempt_langs})" if exempt_langs else "")
            + ". Reject mandatory levels strictly above max CEFR; ignore optional/preferred phrasing."
        )
    else:
        lang_desc = "Evaluate mandatory language requirements against candidate's confirmed CV facts."

    student_status = str(profile.get("studentStatus") or "").strip()
    institution = str(profile.get("studentInstitution") or "").strip()
    target_degree = str(profile.get("targetDegree") or "").strip()
    completed = ", ".join(str(x) for x in (profile.get("completedDegrees") or []))
    excl_fach = bool(stu_filt.get("excludeFachstudiumOnly", False))
    excl_deg = bool(stu_filt.get("excludeCompletedCsStemDegree", False))
    degree_parts = [
        p for p in (
            f"status={student_status}" if student_status else "",
            f"institution={institution}" if institution else "",
            f"target={target_degree}" if target_degree else "",
            f"completed=[{completed}]" if completed else "",
        ) if p
    ]
    degree_desc = "; ".join(degree_parts) if degree_parts else "Evaluate against confirmed CV education facts"

    hours_rule = (
        f"Max {max_hours}h/wk ({preferred_types}). Reject strictly >{max_hours}h full-time-only or [{forbidden_emp}]."
        if exclude_ft
        else f"Preferred: {preferred_types} (up to {max_hours}h/wk). Reject forbidden: [{forbidden_emp}]."
    )

    return (
        "CANDIDATE HARD CONSTRAINTS:\n"
        f"- Hours/Contract: {hours_rule}\n"
        f"- Location: {onsite_desc} OR {remote_desc} (ignore optional events/retreats).\n"
        f"- Languages: {lang_desc}\n"
        f"- Education/Degree: {degree_desc}. "
        f"excludeFachstudiumOnly={excl_fach}, excludeCompletedTargetDegree={excl_deg}."
    )


def build_decision_questions(settings: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """Build concise multi-question schema evaluated by gemini-decision-1 from settings."""
    eff = settings or {}
    profile = eff.get("profile") or {}
    filters = eff.get("filters") or {}
    emp_filt = filters.get("employment") or {}
    loc_filt = filters.get("location") or {}
    lang_filt = filters.get("languageCeiling") or {}
    stu_filt = filters.get("studentStatus") or {}

    max_hours = int(profile.get("maxHoursPerWeek") or 40)
    exclude_ft = bool(emp_filt.get("excludeFulltimeUnlessStudentOrPartTime", False))
    forbidden_emp = ", ".join(str(x) for x in (emp_filt.get("forbidden") or ["Freelance", "B2B", "Contractor"]))
    work_instr = (
        f"Compatible with <= {max_hours}h/week employment without strictly requiring full-time (> {max_hours}h) or forbidden [{forbidden_emp}]."
        if exclude_ft
        else f"Contract type does not mandate forbidden [{forbidden_emp}] and is compatible with candidate's target schedule (up to {max_hours}h/week)."
    )

    cities = ", ".join(str(c) for c in (loc_filt.get("onsiteHybridAllowedCities") or []))
    countries = ", ".join(str(c) for c in (loc_filt.get("remoteAllowedCountries") or []))
    allow_any_onsite = bool(loc_filt.get("allowAnyOnsite", not bool(cities)))
    allow_any_remote = bool(loc_filt.get("allowAnyRemote", not bool(countries)))
    if allow_any_onsite and allow_any_remote:
        loc_instr = "Location/work mode is clearly stated or compatible (onsite, hybrid, or remote without restrictive mismatch)."
    else:
        onsite_txt = "any onsite city" if allow_any_onsite else f"onsite/hybrid in [{cities}]"
        remote_txt = "any remote region" if allow_any_remote else f"remote in [{countries}]"
        loc_instr = f"Allows {onsite_txt} OR {remote_txt} (ignoring optional retreats/events)."

    lang_enabled = bool(lang_filt.get("enabled", False))
    max_cefr = str(lang_filt.get("maxCefr") or "C2")
    lang_instr = (
        f"Mandatory language requirements do not exceed candidate's CEFR ceiling ({max_cefr}) per constraints; ignores optional/preferred phrasing."
        if lang_enabled and max_cefr.upper() != "C2"
        else "Mandatory language requirements are compatible with candidate constraints (ignoring optional/nice-to-have phrasing)."
    )

    excl_fach = bool(stu_filt.get("excludeFachstudiumOnly", False))
    excl_deg = bool(stu_filt.get("excludeCompletedCsStemDegree", False))
    if excl_fach or excl_deg:
        deg_instr = "Compatible with candidate's current student/degree status; respects exclusions for mandatory completed degree or Fachstudium-only restrictions."
    else:
        deg_instr = "Education/degree requirements do not introduce an explicit hard disqualifier against candidate constraints."

    return {
        "work_hours_ok": {"type": "noul", "instructions": work_instr},
        "location_ok": {"type": "noul", "instructions": loc_instr},
        "language_ok": {"type": "noul", "instructions": lang_instr},
        "student_degree_ok": {"type": "noul", "instructions": deg_instr},
        "overall_verdict": {
            "type": "choice",
            "instructions": "Overall hard-eligibility gate verdict respecting negations and optional vs. mandatory wording.",
            "criteria": {
                "eligible": "Meets or stays compatible with hours/contract, location, mandatory language, and degree constraints.",
                "unclear": "Key constraint details are missing or genuinely ambiguous.",
                "ineligible": "Explicitly violates >=1 mandatory hard disqualifier defined in candidate constraints.",
            },
        },
    }


def build_decision_input_text(
    job: dict[str, Any],
    settings: dict[str, Any],
    *,
    max_description_chars: int = DEFAULT_MAX_DESCRIPTION_CHARS,
) -> tuple[str, str]:
    """Return (decision_input_text, stripped_description) for a job row."""
    constraint_header = build_candidate_constraint_summary(settings)
    title = normalize_text(str(job.get("title") or ""))
    company = normalize_text(str(job.get("company") or ""))
    skills = normalize_text(str(job.get("skills") or ""))
    origin = normalize_text(str(job.get("origin") or ""))
    location = normalize_text(str(job.get("location") or ""))
    raw_desc = normalize_text(str(job.get("description") or ""))
    if len(raw_desc) > max_description_chars:
        head_len = min(len(raw_desc), max(900, int(max_description_chars * 0.52)))
        tail_min = min(500, max(200, int(max_description_chars * 0.22)))
        mid_slice = raw_desc[head_len : max(head_len, len(raw_desc) - tail_min)]
        mid_budget = max(0, max_description_chars - head_len - tail_min - 14)
        mid_picked: list[str] = []
        used_mid = 0
        for sent in re.split(r"(?<=[.!?;•\n])\s+", mid_slice):
            s = sent.strip()
            if not s or not _CONSTRAINT_SENTENCE_RE.search(s):
                continue
            if used_mid + len(s) + 1 > mid_budget:
                continue
            mid_picked.append(s)
            used_mid += len(s) + 1
            if used_mid >= mid_budget - 40:
                break
        if mid_picked:
            mid_txt = " ".join(mid_picked)
            rem_tail = max(tail_min, max_description_chars - head_len - len(mid_txt) - 14)
            trimmed_desc = f"{raw_desc[:head_len]}\n...\n{mid_txt}\n...\n{raw_desc[-rem_tail:]}"
        else:
            tail_len = max(0, max_description_chars - head_len - 7)
            trimmed_desc = (
                f"{raw_desc[:head_len]}\n...\n{raw_desc[-tail_len:]}"
                if tail_len > 200
                else raw_desc[:max_description_chars]
            )
    else:
        trimmed_desc = raw_desc

    lines = [
        constraint_header,
        "",
        "JOB POSTING:",
        f"Title: {title}",
        f"Company: {company}",
    ]
    if origin:
        lines.append(f"Origin: {origin}")
    if location:
        lines.append(f"Location: {location}")
    if skills:
        lines.append(f"Skills: {skills}")
    lines.append(f"Description: {trimmed_desc}")
    return "\n".join(lines), raw_desc


def compute_decision_job_fingerprint(
    job: dict[str, Any],
    settings: dict[str, Any],
    *,
    cfg: DecisionGateConfig | None = None,
) -> str:
    """Compute cache fingerprint invalidating whenever job text, gate config, or hard constraints change."""
    resolved = cfg or resolve_decision_gate_config(settings)
    input_text, desc = build_decision_input_text(
        job, settings, max_description_chars=resolved.max_description_chars
    )
    if len(desc) < resolved.min_substantive_chars:
        stub_payload = json.dumps(
            {
                "version": DECISION_GATE_VERSION,
                "stub": True,
                "title": normalize_text(str(job.get("title") or "")),
                "desc": desc,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return f"decision:stub:{hashlib.sha256(stub_payload.encode('utf-8')).hexdigest()[:24]}"

    payload = json.dumps(
        {
            "version": DECISION_GATE_VERSION,
            "model": FIXED_DECISION_MODEL,
            "input": input_text,
            "thresholds": [
                resolved.ineligible_prob_threshold,
                resolved.min_confidence_for_reject,
                resolved.eligible_min_noul,
                resolved.overall_ineligible_min_prob,
            ],
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]
    return f"decision:{FIXED_DECISION_MODEL}:{digest}"


@dataclass(frozen=True, slots=True)
class DecisionOutcome:
    """Aggregated Stage 1 screening outcome mapped to ledger eligibility columns."""

    verdict: str
    quote: str
    requirements_meta: dict[str, Any]
    fingerprint: str
    input_tokens: int


def aggregate_decision_verdict(
    response: DecisionResponse,
    *,
    cfg: DecisionGateConfig,
    fingerprint: str,
    priority_tier: int,
    employment_kind: str,
    location_mode: str,
) -> DecisionOutcome:
    """Map gemini-decision-1 answers conservatively to ELIGIBLE / UNCLEAR / INELIGIBLE."""
    check_keys = ("work_hours_ok", "location_ok", "language_ok", "student_degree_ok")
    checks_meta: dict[str, dict[str, float]] = {}
    failed_checks: list[str] = []

    for key in check_keys:
        ans = response.answers[key]
        if not isinstance(ans, NoulAnswer):
            raise TypeError(f"Expected NoulAnswer for {key!r}")
        fail_prob = round(1.0 - float(ans.noul), 4)
        checks_meta[key] = {
            "noul": round(float(ans.noul), 4),
            "fail_prob": fail_prob,
            "confidence": round(float(ans.confidence), 4),
        }
        if fail_prob >= cfg.ineligible_prob_threshold and ans.confidence >= cfg.min_confidence_for_reject:
            failed_checks.append(f"{key} (fail={fail_prob:.2f}, conf={ans.confidence:.2f})")

    overall = response.answers["overall_verdict"]
    if not isinstance(overall, ChoiceAnswer):
        raise TypeError("Expected ChoiceAnswer for 'overall_verdict'")

    overall_ineligible_prob = float(overall.probabilities.get("ineligible", 0.0))
    overall_hard_reject = (
        overall.choice == "ineligible"
        and overall_ineligible_prob >= cfg.overall_ineligible_min_prob
        and overall.confidence >= cfg.min_confidence_for_reject
    )

    if failed_checks or overall_hard_reject:
        verdict = "INELIGIBLE"
        if failed_checks:
            quote = f"{FIXED_DECISION_MODEL}: " + "; ".join(failed_checks)
        else:
            quote = (
                f"{FIXED_DECISION_MODEL}: overall_verdict=ineligible "
                f"(prob={overall_ineligible_prob:.2f}, conf={overall.confidence:.2f})"
            )
    elif (
        overall.choice == "eligible"
        and overall.confidence >= 0.70
        and all(checks_meta[k]["noul"] >= cfg.eligible_min_noul for k in check_keys)
    ):
        verdict = "ELIGIBLE"
        quote = (
            f"{FIXED_DECISION_MODEL}: eligible "
            f"(conf={overall.confidence:.2f}, latency_ms={response.latency_ms:.0f})"
        )
    else:
        verdict = "UNCLEAR"
        quote = (
            f"{FIXED_DECISION_MODEL}: unclear/borderline -> pass forward "
            f"(overall={overall.choice}, conf={overall.confidence:.2f})"
        )

    meta = {
        "gate_version": DECISION_GATE_VERSION,
        "model": FIXED_DECISION_MODEL,
        "no_fallback": True,
        "decision_verdict": verdict,
        "priority_tier": priority_tier,
        "employment_kind": employment_kind,
        "location_mode": location_mode,
        "checks": checks_meta,
        "overall_verdict": {
            "choice": overall.choice,
            "probabilities": {k: round(float(v), 4) for k, v in overall.probabilities.items()},
            "confidence": round(float(overall.confidence), 4),
        },
        "failed_checks": failed_checks,
        "input_tokens": response.total_input_tokens,
        "output_tokens": response.total_output_tokens,
        "latency_ms": round(response.latency_ms, 1),
    }
    return DecisionOutcome(
        verdict=verdict,
        quote=quote,
        requirements_meta=meta,
        fingerprint=fingerprint,
        input_tokens=response.total_input_tokens,
    )


def persist_decision_outcome(
    conn: sqlite3.Connection,
    *,
    job_id: int,
    outcome: DecisionOutcome,
    first_seen_at: str,
    prev_verdict: str | None,
    now_iso: str,
) -> bool:
    """Persist Decision Gate verdict to eligibility and maintain rank_state readiness."""
    priority_tier = int(outcome.requirements_meta.get("priority_tier") or 3)
    if priority_tier <= 0:
        priority_tier = 3

    conn.execute(
        """
        INSERT INTO eligibility (
            job_id, verdict, quote, quote_hash, requirements_json,
            fingerprint, chunk_count, rank_attempts, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, 1, 0, ?)
        ON CONFLICT(job_id) DO UPDATE SET
            verdict = excluded.verdict,
            quote = excluded.quote,
            quote_hash = excluded.quote_hash,
            requirements_json = excluded.requirements_json,
            fingerprint = excluded.fingerprint,
            updated_at = excluded.updated_at
        """,
        (
            job_id,
            outcome.verdict,
            outcome.quote,
            normalized_hash(outcome.quote),
            json.dumps(outcome.requirements_meta, ensure_ascii=False),
            outcome.fingerprint,
            now_iso,
        ),
    )

    pool_changed = (prev_verdict == "INELIGIBLE") != (outcome.verdict == "INELIGIBLE")
    if outcome.verdict in ("ELIGIBLE", "UNCLEAR"):
        conn.execute(
            """
            INSERT INTO rank_state (
                job_id, rank_fingerprint, score, tier, chunk_count,
                ranked_at, first_seen_at, rank_attempts
            ) VALUES (?, '', ?, ?, 1, NULL, ?, 0)
            ON CONFLICT(job_id) DO NOTHING
            """,
            (job_id, float(priority_tier), f"P{priority_tier}", first_seen_at),
        )
        if prev_verdict == "INELIGIBLE":
            conn.execute(
                "UPDATE rank_state SET ranked_at = NULL, rank_fingerprint = '' WHERE job_id = ?",
                (job_id,),
            )
    return pool_changed


def fetch_pending_decision_jobs(
    conn: sqlite3.Connection,
    settings: dict[str, Any],
    *,
    cfg: DecisionGateConfig,
    force: bool = False,
) -> tuple[list[dict[str, Any]], int]:
    """Return open jobs needing gemini-decision-1 evaluation plus cache-hit count."""
    rows = conn.execute(
        """
        SELECT j.id, j.company, j.title, j.description, j.skills, j.origin,
               j.posted_day, j.first_seen_at,
               e.verdict AS elig_verdict,
               e.fingerprint AS elig_fp,
               e.quote AS elig_quote,
               COALESCE(o.status, '') AS out_status
        FROM jobs j
        LEFT JOIN eligibility e ON e.job_id = j.id
        LEFT JOIN outputs o ON o.job_id = j.id AND o.kind = 'letter'
        WHERE j.closed_at IS NULL
          AND COALESCE(o.status, '') NOT IN ('approved', 'rejected', 'pending_approval', 'auto_ready')
        ORDER BY COALESCE(j.posted_day, substr(j.first_seen_at, 1, 10)) DESC, j.id DESC
        """
    ).fetchall()

    pending: list[dict[str, Any]] = []
    cache_hits = 0
    for r in rows:
        job = dict(r)
        elig_fp = str(job.get("elig_fp") or "")
        # Preserve completed Stage 5 [FACT-n] audits (64-hex SHA or ai: prefix) unless forced.
        is_stage5_audited = bool(
            elig_fp
            and not elig_fp.startswith("stage0:")
            and not elig_fp.startswith("decision:")
        )
        if not force and is_stage5_audited:
            cache_hits += 1
            continue
        # Preserve hard Stage 0 closed/expired records cleanly without wasting Decision calls.
        if (
            not force
            and elig_fp.startswith("stage0:")
            and str(job.get("elig_quote") or "") == "expired_or_closed"
        ):
            cache_hits += 1
            continue
        expected_fp = compute_decision_job_fingerprint(job, settings, cfg=cfg)
        if not force and elig_fp == expected_fp:
            cache_hits += 1
            continue
        job["_expected_fp"] = expected_fp
        pending.append(job)
    return pending, cache_hits


def run_decision_gate_batch(
    *,
    db_path: Path = DEFAULT_DB_PATH,
    backup_path: Path | None = None,
    settings_path: Path = DEFAULT_SETTINGS_PATH,
    settings: dict[str, Any] | None = None,
    limit: int | None = None,
    force: bool = False,
    concurrency: int | None = None,
    transport: httpx.BaseTransport | None = None,
    api_key: str | None = None,
    limiter: GoogleLimiter | None = None,
    now_iso: str | None = None,
) -> dict[str, Any]:
    """Screen open un-gated jobs with gemini-decision-1 before scoring/reranking."""
    eff_settings = settings if settings is not None else load_settings(settings_path)
    cfg = resolve_decision_gate_config(eff_settings)
    ts = now_iso or utc_now_iso()

    conn = connect(db_path=db_path)
    init_schema(conn)
    run_id: int | None = None
    try:
        with conn:
            cur = conn.execute(
                "INSERT INTO runs (started_at, mode) VALUES (?, ?)",
                (ts, "stage1_decision_gate"),
            )
            run_id = int(cur.lastrowid)

        pending, cache_hits = fetch_pending_decision_jobs(
            conn, eff_settings, cfg=cfg, force=force
        )
        total_pending = len(pending)
        if limit is not None and limit >= 0:
            batch = pending[: int(limit)]
        else:
            batch = pending

        stats: dict[str, Any] = {
            "enabled": cfg.enabled,
            "model": FIXED_DECISION_MODEL,
            "no_fallback": True,
            "pending_before": total_pending,
            "cache_hits": cache_hits,
            "attempted": len(batch),
            "evaluated": 0,
            "stub_unclear": 0,
            "eligible": 0,
            "ineligible": 0,
            "unclear": 0,
            "pool_changed_count": 0,
            "input_tokens": 0,
            "errors": 0,
            "stopped_reason": None,
            "sample_errors": [],
            "backup_path": None,
        }

        if not cfg.enabled:
            stats["stopped_reason"] = "disabled"
            with conn:
                conn.execute(
                    "UPDATE runs SET ended_at = ?, result = ? WHERE id = ?",
                    (utc_now_iso(), json.dumps(stats), run_id),
                )
            return stats

        questions = build_decision_questions(eff_settings)
        eff_limiter = limiter or GoogleLimiter(
            requests_per_minute=cfg.requests_per_minute,
            tokens_per_minute=cfg.tokens_per_minute,
            daily_request_cap=cfg.daily_request_cap,
            max_retry_delay_s=cfg.max_retry_delay_s,
        )

        # Partition stub descriptions locally before firing network calls.
        network_items: list[tuple[dict[str, Any], str, int, str, str]] = []
        with conn:
            for job in batch:
                jid = int(job["id"])
                expected_fp = str(job["_expected_fp"])
                pf = evaluate_hard_filters(
                    {
                        "company": job.get("company"),
                        "title": job.get("title"),
                        "description": job.get("description"),
                        "skills": job.get("skills"),
                    },
                    settings=eff_settings,
                )
                prio = pf.priority_tier if pf.priority_tier > 0 else 3
                input_text, raw_desc = build_decision_input_text(
                    job, eff_settings, max_description_chars=cfg.max_description_chars
                )
                if len(raw_desc) < cfg.min_substantive_chars:
                    outcome = DecisionOutcome(
                        verdict="UNCLEAR",
                        quote="incomplete_description: waiting for substantive ad body",
                        requirements_meta={
                            "gate_version": DECISION_GATE_VERSION,
                            "model": FIXED_DECISION_MODEL,
                            "no_fallback": True,
                            "decision_verdict": "UNCLEAR",
                            "stub": True,
                            "description_chars": len(raw_desc),
                            "priority_tier": prio,
                            "employment_kind": pf.employment_kind,
                            "location_mode": pf.location_mode,
                        },
                        fingerprint=expected_fp,
                        input_tokens=0,
                    )
                    if persist_decision_outcome(
                        conn,
                        job_id=jid,
                        outcome=outcome,
                        first_seen_at=str(job.get("first_seen_at") or ts),
                        prev_verdict=job.get("elig_verdict"),
                        now_iso=ts,
                    ):
                        stats["pool_changed_count"] += 1
                    stats["stub_unclear"] += 1
                    stats["unclear"] += 1
                else:
                    network_items.append((job, input_text, prio, pf.employment_kind, pf.location_mode))

        if network_items:
            usage_now = eff_limiter.get_daily_usage(conn)
            remaining_daily = max(0, cfg.daily_request_cap - int(usage_now["requests"]))
            if remaining_daily == 0:
                stats["stopped_reason"] = "daily_cap_reached"
            else:
                dispatch_items = network_items[:remaining_daily]
                if len(dispatch_items) < len(network_items):
                    stats["stopped_reason"] = "daily_cap_will_reach"

                max_workers = max(1, min(16, int(concurrency or cfg.concurrency)))
                with GoogleDecisionClient(
                    model=cfg.model,
                    endpoint=cfg.endpoint,
                    api_key=api_key,
                    limiter=eff_limiter,
                    timeout_s=cfg.timeout_s,
                    max_retries=cfg.max_retries,
                    max_connections=max(4, max_workers * 2),
                    transport=transport,
                ) as client:
                    # Validate secret availability once before spawning workers.
                    client._resolve_api_key()

                    def _eval_one(
                        item: tuple[dict[str, Any], str, int, str, str],
                    ) -> tuple[dict[str, Any], DecisionOutcome]:
                        job, input_text, prio, emp_kind, loc_mode = item
                        resp = client.evaluate(
                            input_text=input_text,
                            questions=questions,
                            conn=None,
                            record_usage=False,
                        )
                        outcome = aggregate_decision_verdict(
                            resp,
                            cfg=cfg,
                            fingerprint=str(job["_expected_fp"]),
                            priority_tier=prio,
                            employment_kind=emp_kind,
                            location_mode=loc_mode,
                        )
                        return job, outcome

                    # Process in bounded chunks to persist progress safely even if interrupted.
                    chunk_size = max(max_workers * 4, 24)
                    fatal_stop: str | None = None
                    for start in range(0, len(dispatch_items), chunk_size):
                        if fatal_stop:
                            break
                        sub = dispatch_items[start : start + chunk_size]
                        chunk_results: list[tuple[dict[str, Any], DecisionOutcome]] = []
                        with ThreadPoolExecutor(max_workers=max_workers) as pool:
                            futures = {pool.submit(_eval_one, item): item[0] for item in sub}
                            for fut in as_completed(futures):
                                job = futures[fut]
                                try:
                                    chunk_results.append(fut.result())
                                except GoogleAuthError as exc:
                                    fatal_stop = "auth_error"
                                    stats["errors"] += 1
                                    if len(stats["sample_errors"]) < 5:
                                        stats["sample_errors"].append(f"job {job['id']}: {exc}")
                                except (GoogleDailyCapReachedError, GoogleQuotaError) as exc:
                                    fatal_stop = "quota_or_daily_cap"
                                    stats["errors"] += 1
                                    if len(stats["sample_errors"]) < 5:
                                        stats["sample_errors"].append(f"job {job['id']}: {exc}")
                                except UpstreamUnavailableError as exc:
                                    stats["errors"] += 1
                                    if len(stats["sample_errors"]) < 5:
                                        stats["sample_errors"].append(f"job {job['id']}: {exc}")
                                except Exception as exc:
                                    stats["errors"] += 1
                                    if len(stats["sample_errors"]) < 5:
                                        stats["sample_errors"].append(
                                            f"job {job['id']}: {type(exc).__name__}: {exc}"
                                        )

                        if chunk_results:
                            req_n = len(chunk_results)
                            tok_n = sum(out.input_tokens for _, out in chunk_results)
                            with conn:
                                for job, outcome in chunk_results:
                                    if persist_decision_outcome(
                                        conn,
                                        job_id=int(job["id"]),
                                        outcome=outcome,
                                        first_seen_at=str(job.get("first_seen_at") or ts),
                                        prev_verdict=job.get("elig_verdict"),
                                        now_iso=ts,
                                    ):
                                        stats["pool_changed_count"] += 1
                                    stats["evaluated"] += 1
                                    stats["input_tokens"] += outcome.input_tokens
                                    if outcome.verdict == "ELIGIBLE":
                                        stats["eligible"] += 1
                                    elif outcome.verdict == "INELIGIBLE":
                                        stats["ineligible"] += 1
                                    else:
                                        stats["unclear"] += 1
                            GoogleLimiter.record_call(
                                conn,
                                requests_delta=req_n,
                                input_tokens_delta=tok_n,
                            )

                    if fatal_stop:
                        stats["stopped_reason"] = fatal_stop

        # If verdicts transitioned the open pool, clear stale non-ineligible rank timestamps
        # so Stage 2 & Stage 3 recompute unpoisoned tiers cleanly.
        if stats["pool_changed_count"] > 0:
            with conn:
                conn.execute(
                    """
                    UPDATE rank_state
                    SET ranked_at = NULL
                    WHERE job_id IN (
                        SELECT j.id FROM jobs j
                        LEFT JOIN eligibility e ON e.job_id = j.id
                        WHERE j.closed_at IS NULL
                          AND COALESCE(e.verdict, '') != 'INELIGIBLE'
                    )
                    """
                )

        if backup_path is not None and (stats["evaluated"] > 0 or stats["stub_unclear"] > 0):
            written = backup_ledger(conn, backup_path=backup_path)
            stats["backup_path"] = str(written)

        daily_after = eff_limiter.get_daily_usage(conn)
        stats["daily_requests_used"] = int(daily_after["requests"])
        stats["daily_request_cap"] = cfg.daily_request_cap

        with conn:
            conn.execute(
                "UPDATE runs SET ended_at = ?, result = ? WHERE id = ?",
                (utc_now_iso(), json.dumps(stats), run_id),
            )
        return stats
    except Exception as exc:
        if run_id is not None:
            with conn:
                conn.execute(
                    "UPDATE runs SET ended_at = ?, error = ? WHERE id = ?",
                    (utc_now_iso(), f"{type(exc).__name__}: {exc}", run_id),
                )
        raise
    finally:
        conn.close()


def build_parser() -> argparse.ArgumentParser:
    """Build CLI parser for standalone Stage 1 gemini-decision-1 gate runs."""
    parser = argparse.ArgumentParser(
        description="ŽYREN JobPilot Stage 1 AI Decision Gate (gemini-decision-1, zero fallback)."
    )
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="SQLite ledger path.")
    parser.add_argument(
        "--backup",
        type=Path,
        default=Path(os.environ.get("JOBPILOT_BACKUP_PATH", "/workspace/data/backup/jobs_ledger_backup.sqlite")),
        help="Backup SQLite path updated once after batch completion.",
    )
    parser.add_argument("--settings", type=Path, default=DEFAULT_SETTINGS_PATH, help="settings.json path.")
    parser.add_argument("--limit", type=int, default=None, help="Maximum pending open jobs to screen.")
    parser.add_argument("--concurrency", type=int, default=None, help="Parallel worker count (1..16).")
    parser.add_argument("--force", action="store_true", help="Re-screen even if decision fingerprint matches.")
    parser.add_argument("--no-backup", action="store_true", help="Skip writing SQLite backup.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for Stage 1 gemini-decision-1 Decision Gate."""
    parser = build_parser()
    args = parser.parse_args(argv)
    summary = run_decision_gate_batch(
        db_path=args.db,
        backup_path=None if args.no_backup else args.backup,
        settings_path=args.settings,
        limit=args.limit,
        force=args.force,
        concurrency=args.concurrency,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
