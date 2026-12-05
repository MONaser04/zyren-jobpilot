"""Live read-only statistics and HTML dashboard renderer for ZYREN JobPilot and n8n."""

from __future__ import annotations

import argparse
import copy
import html
import json
import os
import re
import sqlite3
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final, Sequence

if __package__:
    from .common.ledger import (
        DEFAULT_DB_PATH,
        resolve_stage6_policy,
        rolling_cutoff_day,
        sqlite_state_fingerprint,
    )
else:
    _SCRIPTS_DIR = Path(__file__).resolve().parent
    if str(_SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS_DIR))
    from common.ledger import (
        DEFAULT_DB_PATH,
        resolve_stage6_policy,
        rolling_cutoff_day,
        sqlite_state_fingerprint,
    )

DEFAULT_SETTINGS_PATH: Final[Path] = Path("/workspace/config/settings.json")
VALID_MODE_PROFILES: Final[tuple[str, ...]] = ("approval", "auto_smart", "auto_full")
_MODE_PROFILE_TARGETS: Final[dict[str, tuple[str, bool]]] = {
    "approval": ("approval", True),
    "auto_smart": ("auto", True),
    "auto_full": ("auto", False),
}


def _load_settings(settings_path: Path = DEFAULT_SETTINGS_PATH) -> dict[str, Any]:
    return json.loads(settings_path.read_text(encoding="utf-8"))


def resolve_mode_profile(settings: dict[str, Any]) -> tuple[str, bool, str]:
    """Return canonical (mode, pause_for_gmail, ui_profile) from settings dictionary."""
    raw_mode = str(settings.get("mode", "approval")).strip().lower()
    mode = raw_mode if raw_mode in ("approval", "auto") else "approval"
    approval_cfg = settings.get("approval")
    pause_for_gmail = (
        True
        if mode == "approval"
        else bool(
            approval_cfg.get("pauseForGmail", True)
            if isinstance(approval_cfg, dict)
            else True
        )
    )
    if mode == "approval":
        profile = "approval"
    elif pause_for_gmail:
        profile = "auto_smart"
    else:
        profile = "auto_full"
    return mode, pause_for_gmail, profile


def update_pipeline_mode(
    mode_profile: str,
    *,
    settings_path: Path = DEFAULT_SETTINGS_PATH,
) -> dict[str, Any]:
    """Atomically persist mode and approval.pauseForGmail in config/settings.json."""
    normalized = str(mode_profile).strip().lower()
    if normalized not in _MODE_PROFILE_TARGETS:
        raise ValueError(
            f"Unsupported mode profile {mode_profile!r}; expected one of {VALID_MODE_PROFILES}"
        )
    target_mode, target_pause = _MODE_PROFILE_TARGETS[normalized]
    settings = _load_settings(settings_path)
    settings["mode"] = target_mode
    approval_cfg = settings.get("approval")
    if not isinstance(approval_cfg, dict):
        approval_cfg = {}
    approval_cfg["pauseForGmail"] = target_pause
    settings["approval"] = approval_cfg

    payload_text = json.dumps(settings, indent=2, ensure_ascii=False) + "\n"
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=".settings.",
        suffix=".tmp",
        dir=str(settings_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(payload_text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, settings_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    return {
        "mode": target_mode,
        "pauseForGmail": target_pause,
        "modeProfile": normalized,
    }

DEFAULT_OUT_DIR: Final[Path] = Path("/workspace/out")


def _open_readonly_db(db_path: Path) -> sqlite3.Connection | None:
    """Open the SQLite ledger in read-only URI mode so dashboard reads never block writes."""
    if not db_path.exists():
        return None
    uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("PRAGMA cache_size=-1000")
    conn.execute("PRAGMA temp_store=FILE")
    return conn


def _parse_json_dict(raw: Any) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(str(raw))
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


_STAGE0_REASON_LABELS: Final[dict[str, str]] = {
    "excluded_completed_target_degree": "Required completed degree mismatch",
    "excluded_completed_cs_stem_degree": "Required completed degree mismatch",
    "excluded_expired_posting": "Posting expired (>30 days)",
    "excluded_fachstudium_required": "Active degree enrollment required",
    "excluded_freelance": "Freelance / contractor role",
    "excluded_fulltime_only": "Full-time only (excluded by employment filter)",
    "excluded_language_above_max_cefr": "Language requirement above configured CEFR ceiling",
    "excluded_language_above_b2": "Language requirement above configured CEFR ceiling",
    "excluded_location_outside_allowed": "Outside allowed locations",
    "excluded_location_outside_saarbruecken": "Outside allowed locations",
    "excluded_missing_description": "Missing job description",
    "excluded_remote_outside_allowed": "Remote restriction outside allowed regions",
    "excluded_remote_outside_germany": "Remote restriction outside allowed regions",
    "excluded_senior_or_executive_role": "Senior / executive role",
}
_GENERIC_GATE2_WRAPPER_MSG: Final[str] = (
    "Draft failed Gate 1 or was already marked export_blocked prior to Gate 2."
)
_LINES_EXCEEDED_RE: Final[re.Pattern[str]] = re.compile(
    r"Estimated rendered lines\s+(\d+)\s+exceeds\s+1-page cap\s+(\d+)",
    re.IGNORECASE,
)
_NUMERIC_NOT_FOUND_RE: Final[re.Pattern[str]] = re.compile(
    r"Numeric value\(s\)\s+\[([^\]]+)\]\s+in\s+([a-zA-Z0-9_]+)\s+not found in cited facts\s+\[([^\]]+)\]:.*",
    re.IGNORECASE,
)
_GROUNDED_OVERLAP_RE: Final[re.Pattern[str]] = re.compile(
    r"Sentence has insufficient grounded overlap with cited\s+\[([^\]]+)\]:.*",
    re.IGNORECASE,
)
_MISSING_FACT_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:Missing \[FACT-n\] citation|This sentence contains no \[FACT-n\] citations?)",
    re.IGNORECASE,
)
_CRITIC_VERDICT_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:unsupported|not support|does not state|exceeds|exaggerat|conflat|unverified|hallucinat|missing)\b",
    re.IGNORECASE,
)


def _humanize_gate_reason(raw_msg: str) -> str:
    """Turn verbose internal Gate 1/2 diagnostics into crisp 1-line human summaries."""
    msg = " ".join(str(raw_msg or "").split())
    if not msg:
        return ""

    m_lines = _LINES_EXCEEDED_RE.search(msg)
    if m_lines:
        return f"Letter exceeds 1-page A4 limit ({m_lines.group(1)} / {m_lines.group(2)} lines)"

    m_num = _NUMERIC_NOT_FOUND_RE.match(msg)
    if m_num:
        nums = m_num.group(1).replace("'", "").replace('"', "")
        slot_name = m_num.group(2).replace("_", " ")
        facts_ref = m_num.group(3).replace("'", "").replace('"', "")
        return f"Unverified number/date ({nums}) in {slot_name} (not in {facts_ref})"

    m_ov = _GROUNDED_OVERLAP_RE.match(msg)
    if m_ov:
        facts_ref = m_ov.group(1).replace("'", "").replace('"', "")
        return f"Wording diverges from cited CV facts ({facts_ref})"

    if _MISSING_FACT_RE.search(msg) and len(msg) > 90:
        return "Factual claim is missing a [FACT-n] CV citation"

    if len(msg) <= 155:
        return msg

    # Long Gate 2 critic explanation: prefer a concise verdict/claim sentence over raw FACT dumps.
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-ZÄÖÜ])", msg) if s.strip()]
    for sent in reversed(sentences):
        if _CRITIC_VERDICT_RE.search(sent) and not re.match(r"^\[?FACT-\d+", sent):
            return _clip_reason(sent, 155)
    for sent in sentences:
        if not re.match(r"^\[?FACT-\d+", sent):
            return _clip_reason(sent, 155)
    return _clip_reason(msg, 155)


def _clip_reason(val: Any, max_len: int = 160) -> str:
    text = " ".join(str(val or "").split())
    if len(text) <= max_len:
        return text
    cutoff = text[: max_len - 3].rsplit(" ", 1)[0].strip()
    if len(cutoff) < max_len // 2:
        cutoff = text[: max_len - 3].strip()
    return f"{cutoff}..."


def _format_stage0_reasons(raw_reasons: Any) -> str:
    if not isinstance(raw_reasons, list):
        return ""
    labels: list[str] = []
    seen: set[str] = set()
    for token in raw_reasons:
        code = str(token or "").strip()
        if not code:
            continue
        label = _STAGE0_REASON_LABELS.get(
            code, code.removeprefix("excluded_").replace("_", " ").capitalize()
        )
        if label not in seen:
            seen.add(label)
            labels.append(label)
    return "; ".join(labels)


def _extract_eligibility_reason(
    verdict: str,
    fingerprint: Any,
    req_json_raw: Any,
    quote: Any,
) -> str:
    fp = str(fingerprint or "")
    req = _parse_json_dict(req_json_raw)
    ai_reason = " ".join(str(req.get("reason") or "").split())
    if ai_reason:
        return _clip_reason(ai_reason, 320)
    if fp.startswith("decision:"):
        failed = req.get("failed_checks")
        if isinstance(failed, list) and failed:
            return _clip_reason("Decision Gate: " + "; ".join(str(x) for x in failed), 320)
        quote_clean = " ".join(str(quote or "").split())
        if quote_clean:
            return _clip_reason(quote_clean, 320)
    if fp.startswith("stage0:") or req.get("exclusion_reasons"):
        formatted = _format_stage0_reasons(req.get("exclusion_reasons"))
        if formatted:
            return _clip_reason(formatted, 320)
        fp_tail = fp.removeprefix("stage0:").replace("_", " ").strip()
        if fp_tail:
            return _clip_reason(fp_tail.capitalize(), 320)
    quote_clean = " ".join(str(quote or "").split())
    if quote_clean:
        return _clip_reason(f'Quote: "{quote_clean}"', 320)
    if verdict == "ELIGIBLE":
        return "Passed Stage 5 eligibility check"
    if verdict == "INELIGIBLE":
        return "Rejected in eligibility screening"
    return ""


def _collect_violation_texts(
    violations: Any, *, skip_generic_gate2: bool = False
) -> list[str]:
    if not isinstance(violations, list):
        return []
    out: list[str] = []
    for item in violations:
        if not isinstance(item, dict):
            continue
        picked = ""
        for key in ("message", "explanation", "reason"):
            msg = " ".join(str(item.get(key) or "").split())
            if not msg:
                continue
            if skip_generic_gate2 and msg == _GENERIC_GATE2_WRAPPER_MSG:
                continue
            picked = msg
            break
        if not picked:
            cat = str(item.get("category") or "").strip()
            if cat:
                picked = cat.replace("_", " ")
        if picked and picked not in out:
            out.append(picked)
    return out


def _first_violation_text(violations: Any, *, skip_generic_gate2: bool = False) -> str:
    texts = _collect_violation_texts(violations, skip_generic_gate2=skip_generic_gate2)
    return texts[0] if texts else ""


def _extract_application_reasons(
    status: str,
    verdict: str,
    elig_reason: str,
    body_raw: Any,
) -> tuple[str, str]:
    """Return concise (status_reason, verdict_reason) strings for an output row."""
    status_reason, verdict_reason, _detail = _extract_application_reasons_with_detail(
        status, verdict, elig_reason, body_raw
    )
    return status_reason, verdict_reason


def _extract_application_reasons_with_detail(
    status: str,
    verdict: str,
    elig_reason: str,
    body_raw: Any,
) -> tuple[str, str, str]:
    """Return (concise_status_reason, verdict_reason, full_detail_tooltip) for an output row."""
    body = _parse_json_dict(body_raw)
    gate1_all = _collect_violation_texts((body.get("gate1") or {}).get("violations"))
    gate2 = body.get("gate2") or {}
    gate2_all = _collect_violation_texts(gate2.get("violations"), skip_generic_gate2=True)
    gate1_msg = gate1_all[0] if gate1_all else ""
    gate2_msg = gate2_all[0] if gate2_all else ""
    gate2_summary = " ".join(str(gate2.get("summary") or "").split())
    approval_dec = body.get("approval_decision") or {}
    dec_reason = " ".join(str(approval_dec.get("reason") or "").split())
    flag_val = str(body.get("flag") or "").strip()
    detail_tooltip = ""

    if status == "blocked":
        raw_parts = gate1_all or gate2_all or ([gate2_summary] if gate2_summary else [])
        raw_detail = " | ".join(raw_parts)
        raw_first = gate1_msg or gate2_msg or gate2_summary
        if raw_first:
            status_reason = _clip_reason(_humanize_gate_reason(raw_first), 320)
            detail_tooltip = raw_detail or raw_first
        elif flag_val:
            status_reason = f"Flagged {flag_val}"
            detail_tooltip = status_reason
        else:
            status_reason = _clip_reason(elig_reason or "Blocked by quality/export gate", 320)
            detail_tooltip = elig_reason or status_reason
    elif status == "rejected":
        raw_first = dec_reason or gate1_msg or gate2_msg or gate2_summary or elig_reason
        status_reason = _clip_reason(_humanize_gate_reason(raw_first) if raw_first else "Declined during review", 320)
        detail_tooltip = raw_first or status_reason
    elif status == "approved":
        if dec_reason and not dec_reason.lower().startswith("gmail approval"):
            status_reason = _clip_reason(f"Approved: {dec_reason}", 320)
        elif dec_reason:
            status_reason = "Approved via Gmail"
        else:
            status_reason = "Approved for application"
        detail_tooltip = dec_reason or status_reason
    elif status == "auto_ready":
        status_reason = "Passed Gate 1 & Gate 2 checks (auto-ready)"
        detail_tooltip = status_reason
    elif status == "pending_approval":
        triggers: list[str] = []
        if verdict == "UNCLEAR":
            triggers.append("UNCLEAR fit")
        if body.get("same_family_degraded"):
            triggers.append("same-family AI critic")
        if flag_val:
            triggers.append(flag_val)
        if not triggers:
            triggers.append("manual approval mode")
        status_reason = _clip_reason(
            f"Awaiting review ({', '.join(triggers)})",
            320,
        )
        detail_tooltip = status_reason
    else:
        status_reason = _clip_reason(dec_reason or gate2_summary or elig_reason or status, 320)
        detail_tooltip = status_reason

    return status_reason, elig_reason, detail_tooltip


def _scan_tier_folders(out_dir: Path) -> dict[str, int]:
    counts: dict[str, int] = {"Tier_A": 0, "Tier_B": 0, "Tier_C": 0, "Tier_Other": 0}
    if not out_dir.exists():
        return counts
    for key in counts:
        sub = out_dir / key
        if sub.is_dir():
            counts[key] = sum(
                1
                for entry in sub.iterdir()
                if entry.is_dir() and not entry.name.startswith((".", "_"))
            )
    return counts


_DASHBOARD_CACHE_MAX_ENTRIES: Final[int] = 2
_DASHBOARD_CACHE_TTL_SEC: Final[float] = 120.0
_DASHBOARD_CACHE: dict[tuple[object, ...], tuple[float, dict[str, Any]]] = {}
_DASHBOARD_CACHE_LOCK = threading.Lock()


def clear_dashboard_cache() -> None:
    """Clear the bounded version-keyed dashboard statistics cache."""
    with _DASHBOARD_CACHE_LOCK:
        _DASHBOARD_CACHE.clear()


def _safe_path_sig(path: Path) -> tuple[int, int, int, int] | None:
    try:
        st = path.stat()
        return (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    except OSError:
        return None


def _out_dir_signature(out_dir: Path) -> tuple[object, ...]:
    tier_sigs: list[object] = [_safe_path_sig(out_dir)]
    for key in ("Tier_A", "Tier_B", "Tier_C", "Tier_Other"):
        tier_sigs.append((key, _safe_path_sig(out_dir / key)))
    return tuple(tier_sigs)


def collect_dashboard_stats(
    *,
    db_path: Path = DEFAULT_DB_PATH,
    settings_path: Path = DEFAULT_SETTINGS_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Collect live pipeline counts per stage, tier, approval status, and board source."""
    resolved_db = Path(db_path).resolve()
    resolved_settings = Path(settings_path).resolve()
    resolved_out = Path(out_dir).resolve()
    now_dt = datetime.now(timezone.utc).replace(microsecond=0)
    now_utc = now_dt.isoformat()
    cache_key: tuple[object, ...] | None = None
    if use_cache:
        cache_key = (
            str(resolved_db),
            str(resolved_settings),
            str(resolved_out),
            now_utc[:10],
            sqlite_state_fingerprint(resolved_db),
            _safe_path_sig(resolved_settings),
            _out_dir_signature(resolved_out),
        )
        now_mono = time.monotonic()
        with _DASHBOARD_CACHE_LOCK:
            cached_entry = _DASHBOARD_CACHE.get(cache_key)
            if cached_entry is not None:
                cached_at, cached_payload = cached_entry
                if (now_mono - cached_at) <= _DASHBOARD_CACHE_TTL_SEC:
                    return copy.deepcopy(cached_payload)
                del _DASHBOARD_CACHE[cache_key]

    settings = _load_settings(settings_path) if settings_path.exists() else {}
    configured_boards = list(settings.get("boards") or [])
    scoring_cfg = settings.get("scoring") or {}
    freshness_cfg = settings.get("freshness") or {}
    max_age_days = int(freshness_cfg.get("maxAgeDays", 30))
    tz_name = str(freshness_cfg.get("timezone", "Europe/Berlin"))
    cutoff_day = rolling_cutoff_day(max_age_days=max_age_days, tz_name=tz_name)

    resolved_mode, pause_for_gmail, mode_profile = resolve_mode_profile(settings)
    overview: dict[str, Any] = {
        "total_jobs": 0,
        "open_jobs": 0,
        "closed_or_expired": 0,
        "prefilter_rejected": 0,
        "prefilter_passed": 0,
        "ranked_total": 0,
        "ranked_open": 0,
        "tiers_total": {"A": 0, "B": 0, "C": 0, "other": 0},
        "tiers_open": {"A": 0, "B": 0, "C": 0, "other": 0},
        "ai_evaluated_total": 0,
        "ai_eligible": 0,
        "ai_ineligible": 0,
        "ai_unclear": 0,
        "decision_gate": {
            "enabled": bool((settings.get("decisionGate") or {}).get("enabled", False)),
            "model": str((settings.get("decisionGate") or {}).get("model") or "gemini-decision-1"),
            "evaluated_total": 0,
            "eligible": 0,
            "ineligible": 0,
            "unclear": 0,
            "today_requests": 0,
            "daily_request_cap": int((settings.get("decisionGate") or {}).get("dailyRequestCap", 15000)),
        },
        "pending_ai_total": 0,
        "pending_ai_by_tier": {"A": 0, "B": 0, "C": 0},
        "outputs": {
            "total": 0,
            "approved": 0,
            "pending_approval": 0,
            "auto_ready": 0,
            "rejected": 0,
            "blocked": 0,
            "other": 0,
        },
        "stage6_pending_export": 0,
        "today_spend": {
            "utc_date": now_utc[:10],
            "ai_passes": 0,
            "llm_calls": 0,
            "retrieval_calls": 0,
            "spend_usd": 0.0,
        },
        "caps_config": {
            "mode": resolved_mode,
            "pauseForGmail": pause_for_gmail,
            "modeProfile": mode_profile,
            "dailyCostCapUsd": settings.get("dailyCostCapUsd", 0),
            "dailyAiPassCap": settings.get("dailyAiPassCap", 0),
            "maxJobsPerRun": settings.get("maxJobsPerRun", 0),
            "scoringPoolLimit": scoring_cfg.get("scoringPoolLimit", 0),
            "topNCandidates": scoring_cfg.get("topNCandidates", 0),
        },
    }
    sources_list: list[dict[str, Any]] = []
    origins_summary: list[dict[str, Any]] = []
    applications: list[dict[str, Any]] = []
    rejected_jobs: list[dict[str, Any]] = []
    recent_runs: list[dict[str, Any]] = []
    active_run: dict[str, Any] | None = None
    metrics_by_source: dict[str, dict[str, Any]] = {}
    state_by_source: dict[str, dict[str, Any]] = {}

    conn = _open_readonly_db(db_path)
    if conn is not None:
        try:
            job_agg = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_jobs,
                    COALESCE(SUM(CASE WHEN closed_at IS NULL THEN 1 ELSE 0 END), 0) AS open_jobs
                FROM jobs
                """
            ).fetchone()
            if job_agg is not None:
                overview["total_jobs"] = int(job_agg["total_jobs"] or 0)
                overview["open_jobs"] = int(job_agg["open_jobs"] or 0)
            overview["closed_or_expired"] = max(0, overview["total_jobs"] - overview["open_jobs"])

            elig_agg = conn.execute(
                """
                SELECT
                    COALESCE(SUM(CASE
                        WHEN SUBSTR(COALESCE(fingerprint, ''), 1, 7) = 'stage0:'
                         AND COALESCE(verdict, '') = 'INELIGIBLE'
                        THEN 1 ELSE 0 END), 0) AS prefilter_rejected,
                    COALESCE(SUM(CASE
                        WHEN SUBSTR(COALESCE(fingerprint, ''), 1, 7) != 'stage0:'
                        THEN 1 ELSE 0 END), 0) AS ai_evaluated_total,
                    COALESCE(SUM(CASE
                        WHEN SUBSTR(COALESCE(fingerprint, ''), 1, 7) != 'stage0:'
                         AND verdict = 'ELIGIBLE'
                        THEN 1 ELSE 0 END), 0) AS ai_eligible,
                    COALESCE(SUM(CASE
                        WHEN SUBSTR(COALESCE(fingerprint, ''), 1, 7) != 'stage0:'
                         AND verdict = 'INELIGIBLE'
                        THEN 1 ELSE 0 END), 0) AS ai_ineligible,
                    COALESCE(SUM(CASE
                        WHEN SUBSTR(COALESCE(fingerprint, ''), 1, 7) != 'stage0:'
                         AND verdict = 'UNCLEAR'
                        THEN 1 ELSE 0 END), 0) AS ai_unclear,
                    COALESCE(SUM(CASE
                        WHEN SUBSTR(COALESCE(fingerprint, ''), 1, 9) = 'decision:'
                        THEN 1 ELSE 0 END), 0) AS dg_total,
                    COALESCE(SUM(CASE
                        WHEN SUBSTR(COALESCE(fingerprint, ''), 1, 9) = 'decision:'
                         AND verdict = 'ELIGIBLE'
                        THEN 1 ELSE 0 END), 0) AS dg_eligible,
                    COALESCE(SUM(CASE
                        WHEN SUBSTR(COALESCE(fingerprint, ''), 1, 9) = 'decision:'
                         AND verdict = 'INELIGIBLE'
                        THEN 1 ELSE 0 END), 0) AS dg_ineligible,
                    COALESCE(SUM(CASE
                        WHEN SUBSTR(COALESCE(fingerprint, ''), 1, 9) = 'decision:'
                         AND verdict = 'UNCLEAR'
                        THEN 1 ELSE 0 END), 0) AS dg_unclear
                FROM eligibility
                """
            ).fetchone()
            if elig_agg is not None:
                overview["prefilter_rejected"] = int(elig_agg["prefilter_rejected"] or 0)
                overview["ai_evaluated_total"] = int(elig_agg["ai_evaluated_total"] or 0)
                overview["ai_eligible"] = int(elig_agg["ai_eligible"] or 0)
                overview["ai_ineligible"] = int(elig_agg["ai_ineligible"] or 0)
                overview["ai_unclear"] = int(elig_agg["ai_unclear"] or 0)
                overview["decision_gate"]["evaluated_total"] = int(elig_agg["dg_total"] or 0)
                overview["decision_gate"]["eligible"] = int(elig_agg["dg_eligible"] or 0)
                overview["decision_gate"]["ineligible"] = int(elig_agg["dg_ineligible"] or 0)
                overview["decision_gate"]["unclear"] = int(elig_agg["dg_unclear"] or 0)
            try:
                dg_row = conn.execute(
                    "SELECT daily_date, daily_requests FROM source_state WHERE source_id = 'google:decisions_daily'"
                ).fetchone()
                if dg_row is not None and str(dg_row["daily_date"] or "") == now_utc[:10]:
                    overview["decision_gate"]["today_requests"] = int(dg_row["daily_requests"] or 0)
            except sqlite3.Error:
                pass
            overview["prefilter_passed"] = max(
                0, overview["total_jobs"] - overview["prefilter_rejected"]
            )

            rank_agg_rows = conn.execute(
                """
                SELECT
                    CASE WHEN rs.tier IN ('A', 'B', 'C') THEN rs.tier ELSE 'other' END AS norm_key,
                    COUNT(*) AS total_cnt,
                    COALESCE(SUM(CASE WHEN j.closed_at IS NULL THEN 1 ELSE 0 END), 0) AS open_cnt,
                    COALESCE(SUM(CASE
                        WHEN j.closed_at IS NULL
                         AND rs.tier IN ('A', 'B', 'C')
                         AND NOT EXISTS (SELECT 1 FROM eligibility e WHERE e.job_id = rs.job_id)
                         AND (j.posted_day IS NULL OR j.posted_day = '' OR CAST(j.posted_day AS TEXT) >= ?)
                        THEN 1 ELSE 0 END), 0) AS pending_ai_cnt
                FROM rank_state rs
                JOIN jobs j ON j.id = rs.job_id
                GROUP BY norm_key
                """,
                (cutoff_day,),
            ).fetchall()
            for r in rank_agg_rows:
                norm_key = str(r["norm_key"])
                t_cnt = int(r["total_cnt"] or 0)
                o_cnt = int(r["open_cnt"] or 0)
                p_cnt = int(r["pending_ai_cnt"] or 0)
                overview["tiers_total"][norm_key] += t_cnt
                overview["ranked_total"] += t_cnt
                overview["tiers_open"][norm_key] += o_cnt
                overview["ranked_open"] += o_cnt
                if norm_key in ("A", "B", "C"):
                    overview["pending_ai_by_tier"][norm_key] += p_cnt
                    overview["pending_ai_total"] += p_cnt

            out_agg_rows = conn.execute(
                """
                SELECT
                    CASE WHEN status IN ('approved', 'pending_approval', 'auto_ready', 'rejected', 'blocked')
                         THEN status ELSE 'other' END AS status_key,
                    COUNT(*) AS cnt
                FROM outputs
                WHERE kind = 'letter'
                GROUP BY status_key
                """
            ).fetchall()
            for r in out_agg_rows:
                skey = str(r["status_key"])
                cnt = int(r["cnt"] or 0)
                overview["outputs"]["total"] += cnt
                overview["outputs"][skey] += cnt

            stage6_tiers, stage6_allow_unclear = resolve_stage6_policy(settings)
            s6_verdicts = ("ELIGIBLE", "UNCLEAR") if stage6_allow_unclear else ("ELIGIBLE",)
            s6_verdict_placeholders = ", ".join("?" for _ in s6_verdicts)
            s6_tier_placeholders = ", ".join("?" for _ in stage6_tiers)
            s6_tier_pred = (
                f"(rs.job_id IS NULL OR rs.tier IN ({s6_tier_placeholders}))"
                if "C" in stage6_tiers
                else f"rs.tier IN ({s6_tier_placeholders})"
            )
            pending_s6_row = conn.execute(
                f"""
                SELECT (
                    SELECT COUNT(*)
                    FROM (
                        SELECT DISTINCT e.job_id
                        FROM eligibility e
                        JOIN jobs j ON j.id = e.job_id
                        LEFT JOIN rank_state rs ON rs.job_id = j.id
                        WHERE e.verdict IN ({s6_verdict_placeholders})
                          AND j.closed_at IS NULL
                          AND (j.posted_day IS NULL OR j.posted_day = '' OR CAST(j.posted_day AS TEXT) >= ?)
                          AND {s6_tier_pred}
                          AND NOT EXISTS (
                              SELECT 1 FROM outputs o WHERE o.job_id = j.id AND o.kind = 'letter'
                          )
                    )
                ) + (
                    SELECT COUNT(*)
                    FROM (
                        SELECT DISTINCT e.job_id
                        FROM eligibility e
                        JOIN jobs j ON j.id = e.job_id
                        LEFT JOIN rank_state rs ON rs.job_id = j.id
                        WHERE e.verdict IN ({s6_verdict_placeholders})
                          AND j.closed_at IS NULL
                          AND (j.posted_day IS NULL OR j.posted_day = '' OR CAST(j.posted_day AS TEXT) >= ?)
                          AND {s6_tier_pred}
                    ) ej
                    JOIN outputs o ON o.job_id = ej.job_id AND o.kind = 'letter'
                    WHERE COALESCE(o.included, 0) = 0
                      AND COALESCE(o.status, 'other') NOT IN (
                          'approved', 'rejected', 'pending_approval', 'auto_ready', 'blocked'
                      )
                ) AS pending_export_cnt
                """,
                (*s6_verdicts, cutoff_day, *stage6_tiers, *s6_verdicts, cutoff_day, *stage6_tiers),
            ).fetchone()
            if pending_s6_row is not None:
                overview["stage6_pending_export"] = int(pending_s6_row["pending_export_cnt"] or 0)

            spend_row = conn.execute(
                "SELECT utc_date, spend_usd, llm_calls, retrieval_calls, ai_passes FROM daily_spend WHERE utc_date = ?",
                (now_utc[:10],),
            ).fetchone()
            if spend_row is not None:
                overview["today_spend"] = {
                    "utc_date": str(spend_row["utc_date"]),
                    "ai_passes": int(spend_row["ai_passes"] or 0),
                    "llm_calls": int(spend_row["llm_calls"] or 0),
                    "retrieval_calls": int(spend_row["retrieval_calls"] or 0),
                    "spend_usd": float(spend_row["spend_usd"] or 0.0),
                }

            source_agg_rows = conn.execute(
                """
                SELECT
                    jl.source_id AS source_id,
                    COUNT(*) AS total_listings,
                    COALESCE(SUM(CASE WHEN j.closed_at IS NULL THEN 1 ELSE 0 END), 0) AS open_listings,
                    COALESCE(SUM(CASE WHEN EXISTS (
                        SELECT 1 FROM rank_state rs WHERE rs.job_id = j.id
                    ) THEN 1 ELSE 0 END), 0) AS passed_prefilter_ranked,
                    COALESCE(SUM(CASE WHEN EXISTS (
                        SELECT 1 FROM eligibility e
                        WHERE e.job_id = j.id
                          AND SUBSTR(COALESCE(e.fingerprint, ''), 1, 7) != 'stage0:'
                          AND e.verdict IN ('ELIGIBLE', 'UNCLEAR')
                    ) THEN 1 ELSE 0 END), 0) AS ai_eligible_or_unclear,
                    COALESCE(SUM(CASE WHEN EXISTS (
                        SELECT 1 FROM outputs o
                        WHERE o.job_id = j.id
                          AND o.kind = 'letter'
                          AND o.status = 'approved'
                    ) THEN 1 ELSE 0 END), 0) AS approved_count
                FROM (SELECT DISTINCT source_id, job_id FROM job_listings) jl
                JOIN jobs j ON j.id = jl.job_id
                GROUP BY jl.source_id
                """
            ).fetchall()
            for r in source_agg_rows:
                sid = str(r["source_id"])
                metrics_by_source[sid] = {
                    "source_id": sid,
                    "total_listings": int(r["total_listings"] or 0),
                    "open_listings": int(r["open_listings"] or 0),
                    "passed_prefilter_ranked": int(r["passed_prefilter_ranked"] or 0),
                    "ai_eligible_or_unclear": int(r["ai_eligible_or_unclear"] or 0),
                    "approved_count": int(r["approved_count"] or 0),
                }

            state_rows = conn.execute(
                "SELECT source_id, discovered_at, payload_json FROM source_state WHERE source_id LIKE 'board:%'"
            ).fetchall()
            for r in state_rows:
                sid = str(r["source_id"]).removeprefix("board:")
                state_by_source[sid] = {
                    "last_scanned_at": r["discovered_at"],
                    "payload": _parse_json_dict(r["payload_json"]),
                }

            origin_agg_rows = conn.execute(
                """
                SELECT
                    CASE WHEN j.origin IS NULL OR j.origin = '' THEN 'unknown' ELSE CAST(j.origin AS TEXT) END AS origin,
                    COUNT(*) AS total_jobs,
                    COALESCE(SUM(CASE WHEN j.closed_at IS NULL THEN 1 ELSE 0 END), 0) AS open_jobs,
                    COALESCE(SUM(CASE WHEN EXISTS (
                        SELECT 1 FROM rank_state rs WHERE rs.job_id = j.id
                    ) THEN 1 ELSE 0 END), 0) AS ranked_jobs,
                    COALESCE(SUM(CASE WHEN EXISTS (
                        SELECT 1 FROM eligibility e
                        WHERE e.job_id = j.id
                          AND SUBSTR(COALESCE(e.fingerprint, ''), 1, 7) != 'stage0:'
                          AND e.verdict IN ('ELIGIBLE', 'UNCLEAR')
                    ) THEN 1 ELSE 0 END), 0) AS eligible_unclear,
                    COALESCE(SUM(CASE WHEN EXISTS (
                        SELECT 1 FROM outputs o
                        WHERE o.job_id = j.id
                          AND o.kind = 'letter'
                          AND o.status = 'approved'
                    ) THEN 1 ELSE 0 END), 0) AS approved_jobs
                FROM jobs j
                GROUP BY origin
                ORDER BY total_jobs DESC, origin ASC
                """
            ).fetchall()
            origins_summary = [
                {
                    "origin": str(r["origin"]),
                    "total_jobs": int(r["total_jobs"] or 0),
                    "open_jobs": int(r["open_jobs"] or 0),
                    "ranked_jobs": int(r["ranked_jobs"] or 0),
                    "eligible_unclear": int(r["eligible_unclear"] or 0),
                    "approved_jobs": int(r["approved_jobs"] or 0),
                }
                for r in origin_agg_rows
            ]

            app_rows = conn.execute(
                """
                SELECT o.job_id,
                       j.company,
                       j.title,
                       j.origin,
                       j.apply_url,
                       rs.tier,
                       e.verdict,
                       e.fingerprint AS eligibility_fingerprint,
                       e.quote AS eligibility_quote,
                       e.requirements_json,
                       o.status,
                       o.included,
                       o.path,
                       o.body,
                       o.reviewed_at,
                       o.approved_at,
                       o.created_at
                  FROM outputs o
                  JOIN jobs j ON j.id = o.job_id
                  LEFT JOIN rank_state rs ON rs.job_id = o.job_id
                  LEFT JOIN eligibility e ON e.job_id = o.job_id
                 WHERE o.kind = 'letter'
                 ORDER BY CASE COALESCE(o.status, '')
                              WHEN 'pending_approval' THEN 0
                              WHEN 'approved' THEN 1
                              WHEN 'auto_ready' THEN 2
                              WHEN 'blocked' THEN 3
                              WHEN 'rejected' THEN 4
                              ELSE 5
                          END,
                          CASE COALESCE(rs.tier, 'Z')
                              WHEN 'A' THEN 0
                              WHEN 'B' THEN 1
                              WHEN 'C' THEN 2
                              ELSE 3
                          END,
                          o.id DESC
                 LIMIT 150
                """
            ).fetchall()
            for r in app_rows:
                item = dict(r)
                verdict_str = str(item.get("verdict") or "-")
                status_str = str(item.get("status") or "unknown")
                elig_reason = _extract_eligibility_reason(
                    verdict_str,
                    item.pop("eligibility_fingerprint", ""),
                    item.pop("requirements_json", None),
                    item.pop("eligibility_quote", None),
                )
                status_reason, verdict_reason, status_detail = _extract_application_reasons_with_detail(
                    status_str,
                    verdict_str,
                    elig_reason,
                    item.pop("body", None),
                )
                item["tier"] = str(item.get("tier") or "-")
                item["verdict"] = verdict_str
                item["status"] = status_str
                item["status_reason"] = status_reason
                item["status_reason_detail"] = status_detail
                item["verdict_reason"] = verdict_reason
                item["reason_summary"] = (
                    f"{status_reason} — AI Fit: {verdict_reason}"
                    if verdict_reason and verdict_reason != status_reason
                    else status_reason
                )
                item["file_exists"] = bool(item.get("path") and Path(str(item["path"])).exists())
                applications.append(item)

            reject_sql = """
                SELECT j.id AS job_id,
                       j.company,
                       j.title,
                       j.origin,
                       j.apply_url,
                       rs.tier,
                       top_e.verdict,
                       top_e.fingerprint,
                       top_e.quote,
                       top_e.requirements_json,
                       top_e.updated_at
                  FROM (
                      SELECT job_id, verdict, fingerprint, quote, requirements_json, updated_at
                        FROM eligibility e
                       WHERE e.verdict = 'INELIGIBLE'
                         AND {stage_pred}
                       ORDER BY e.updated_at DESC, e.job_id DESC
                       LIMIT ?
                  ) AS top_e
                  JOIN jobs j ON j.id = top_e.job_id
                  LEFT JOIN rank_state rs ON rs.job_id = top_e.job_id
                 ORDER BY top_e.updated_at DESC, j.id DESC
            """
            for stage_code, stage_pred, limit_n in (
                (
                    "ai",
                    "SUBSTR(COALESCE(e.fingerprint, ''), 1, 7) != 'stage0:' "
                    "AND SUBSTR(COALESCE(e.fingerprint, ''), 1, 9) != 'decision:'",
                    60,
                ),
                ("decision", "SUBSTR(COALESCE(e.fingerprint, ''), 1, 9) = 'decision:'", 40),
                ("stage0", "SUBSTR(COALESCE(e.fingerprint, ''), 1, 7) = 'stage0:'", 25),
            ):
                stage_label = (
                    "AI Eligibility"
                    if stage_code == "ai"
                    else ("Decision Gate" if stage_code == "decision" else "Stage 0 Filter")
                )
                for rr in conn.execute(
                    reject_sql.format(stage_pred=stage_pred), (limit_n,)
                ):
                    reason_text = _extract_eligibility_reason(
                        "INELIGIBLE",
                        rr["fingerprint"],
                        rr["requirements_json"],
                        rr["quote"],
                    )
                    rejected_jobs.append(
                        {
                            "job_id": int(rr["job_id"]),
                            "company": str(rr["company"] or ""),
                            "title": str(rr["title"] or ""),
                            "origin": str(rr["origin"] or ""),
                            "apply_url": str(rr["apply_url"] or ""),
                            "tier": str(rr["tier"] or "-"),
                            "verdict": "INELIGIBLE",
                            "stage": stage_code,
                            "stage_label": stage_label,
                            "reason": reason_text,
                            "quote": _clip_reason(rr["quote"], 220),
                            "updated_at": rr["updated_at"],
                        }
                    )

            run_rows = conn.execute(
                """
                SELECT id, started_at, ended_at, mode, result, error
                  FROM runs
                 ORDER BY id DESC
                 LIMIT 15
                """
            ).fetchall()
            for r in run_rows:
                parsed_res = _parse_json_dict(r["result"])
                status_label = (
                    "error"
                    if r["error"]
                    else ("running" if r["ended_at"] is None else "completed")
                )
                entry = {
                    "id": int(r["id"]),
                    "started_at": r["started_at"],
                    "ended_at": r["ended_at"],
                    "mode": r["mode"],
                    "status": status_label,
                    "error": r["error"],
                    "summary": parsed_res,
                }
                recent_runs.append(entry)
                if active_run is None and status_label == "running":
                    active_run = entry
        finally:
            conn.close()

    static_meta = {
        str(b.get("id")): str(b.get("type") or "")
        for b in configured_boards
        if isinstance(b, dict) and b.get("id")
    }
    all_source_ids = sorted(
        set(static_meta.keys())
        | set(metrics_by_source.keys())
        | set(state_by_source.keys())
    )
    for sid in all_source_ids:
        m = metrics_by_source.get(sid, {})
        st = state_by_source.get(sid, {})
        payload = st.get("payload") or {}
        total_l = int(m.get("total_listings") or 0)
        sources_list.append(
            {
                "source_id": sid,
                "board_type": static_meta.get(sid, "cdx_discovered"),
                "is_static_board": sid in static_meta,
                "total_listings": total_l,
                "open_listings": int(m.get("open_listings") or 0),
                "closed_listings": max(0, total_l - int(m.get("open_listings") or 0)),
                "passed_prefilter_ranked": int(m.get("passed_prefilter_ranked") or 0),
                "ai_eligible_or_unclear": int(m.get("ai_eligible_or_unclear") or 0),
                "approved_count": int(m.get("approved_count") or 0),
                "last_scanned_at": st.get("last_scanned_at"),
                "last_scan_processed": payload.get("processed"),
                "last_scan_prefilter_passed": payload.get("prefilter_passed"),
            }
        )
    sources_list.sort(
        key=lambda x: (-int(x["total_listings"]), -int(x["passed_prefilter_ranked"]), str(x["source_id"]))
    )

    result: dict[str, Any] = {
        "generated_at_utc": now_utc,
        "db_exists": db_path.exists(),
        "cutoff_day": cutoff_day,
        "overview": overview,
        "tier_folders_on_disk": _scan_tier_folders(out_dir),
        "origins": origins_summary,
        "sources": sources_list,
        "applications": applications,
        "rejected_jobs": rejected_jobs,
        "recent_runs": recent_runs,
        "active_run": active_run,
    }
    if use_cache and cache_key is not None:
        with _DASHBOARD_CACHE_LOCK:
            if cache_key not in _DASHBOARD_CACHE:
                while len(_DASHBOARD_CACHE) >= _DASHBOARD_CACHE_MAX_ENTRIES:
                    oldest_key = next(iter(_DASHBOARD_CACHE))
                    del _DASHBOARD_CACHE[oldest_key]
            _DASHBOARD_CACHE[cache_key] = (time.monotonic(), copy.deepcopy(result))
    return result


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def _fmt_ts(ts: Any) -> str:
    s = str(ts or "").strip()
    if not s:
        return "—"
    return s.replace("T", " ")[:19]


def _status_badge_html(status: str) -> str:
    mapping = {
        "approved": ("Approved", "badge-ok"),
        "pending_approval": ("Pending Approval", "badge-warn"),
        "auto_ready": ("Auto Ready", "badge-info"),
        "rejected": ("Declined", "badge-muted"),
        "blocked": ("Blocked (Review)", "badge-err"),
        "completed": ("Completed", "badge-ok"),
        "running": ("Running", "badge-warn"),
        "error": ("Error", "badge-err"),
    }
    label, cls = mapping.get(status, (status, "badge-muted"))
    return f'<span class="badge {cls}">{_esc(label)}</span>'


def _render_app_reason_cell(app: dict[str, Any]) -> str:
    status_reason = str(app.get("status_reason") or "").strip()
    status_detail = str(app.get("status_reason_detail") or status_reason).strip()
    verdict_reason = str(app.get("verdict_reason") or "").strip()
    parts: list[str] = []
    if status_reason:
        parts.append(
            f'<div class="reason-main" title="{_esc(status_detail)}">'
            f"{_esc(_clip_reason(status_reason, 155))}</div>"
        )
    if verdict_reason and verdict_reason != status_reason:
        parts.append(
            f'<div class="reason-sub muted" title="{_esc(verdict_reason)}">'
            f"AI Fit: {_esc(_clip_reason(verdict_reason, 120))}</div>"
        )
    if not parts:
        parts.append('<span class="muted">—</span>')
    return f'<td class="reason-cell">{"".join(parts)}</td>'


def _render_reject_stage_badge(stage: str, stage_label: str) -> str:
    if stage == "ai":
        cls = "badge-err"
    elif stage == "decision":
        cls = "badge-warn"
    else:
        cls = "badge-muted"
    return f'<span class="badge {cls}">{_esc(stage_label)}</span>'


def render_dashboard_html(stats: dict[str, Any]) -> str:
    """Render a standalone English LTR HTML analytics dashboard for ZYREN JobPilot."""
    ov = stats["overview"]
    outs = ov["outputs"]
    tiers_t = ov["tiers_total"]
    pend_t = ov["pending_ai_by_tier"]
    spend = ov["today_spend"]
    caps = ov["caps_config"]
    folders = stats["tier_folders_on_disk"]
    active_run = stats.get("active_run")

    uncapped = (
        int(caps.get("dailyAiPassCap") or 0) <= 0
        and int(caps.get("maxJobsPerRun") or 0) <= 0
    )
    cap_badge = (
        '<span class="badge badge-ok">Uncapped (Full Market)</span>'
        if uncapped
        else f'<span class="badge badge-warn">Daily AI Cap: {int(caps.get("dailyAiPassCap") or 0)}</span>'
    )
    _, _, fallback_profile = resolve_mode_profile(
        {
            "mode": caps.get("mode", "approval"),
            "approval": {"pauseForGmail": caps.get("pauseForGmail", True)},
        }
    )
    mode_profile = str(caps.get("modeProfile") or fallback_profile)
    if mode_profile not in _MODE_PROFILE_TARGETS:
        mode_profile = fallback_profile
    mode_meta = {
        "approval": (
            "Approval Mode",
            "badge-info",
            "Approval Mode active: every exported cover letter pauses on Gmail.",
        ),
        "auto_smart": (
            "Auto Smart",
            "badge-ok",
            "Auto Smart active: clean ELIGIBLE letters skip Gmail (auto_ready); flagged or UNCLEAR letters pause on Gmail.",
        ),
        "auto_full": (
            "Auto Full (No Gmail)",
            "badge-warn",
            "Auto Full active: zero Gmail pauses — all passing cover letters save as auto_ready.",
        ),
    }
    mode_label, mode_badge_cls, mode_desc = mode_meta[mode_profile]
    mode_badge = f'<span id="topModeBadge" class="badge {mode_badge_cls}">{_esc(mode_label)}</span>'

    active_banner = ""
    if active_run:
        active_banner = (
            '<div class="banner banner-running">'
            f'<strong>Running Now:</strong> Run #{int(active_run["id"])} '
            f'(mode: <code>{_esc(active_run["mode"])}</code> — started {_esc(_fmt_ts(active_run["started_at"]))} UTC). '
            'Live metrics are queried read-only from SQLite.'
            "</div>"
        )

    origin_pills = "".join(
        f'<div class="origin-pill">'
        f'<span class="origin-name">{_esc(o["origin"])}</span>'
        f'<span class="origin-nums">{int(o["total_jobs"])} jobs'
        f' · Ranked: {int(o["ranked_jobs"])}'
        f' · Approved: {int(o["approved_jobs"])}</span>'
        f"</div>"
        for o in stats["origins"]
    )

    source_rows_html = "".join(
        f'<tr class="source-row" data-count="{int(s["total_listings"])}">'
        f'<td class="mono">{_esc(s["source_id"])}</td>'
        f'<td>{_esc("Configured Board" if s["is_static_board"] else "CDX Discovered")} '
        f'<small class="muted">({_esc(s["board_type"])})</small></td>'
        f'<td class="num"><strong>{int(s["total_listings"])}</strong></td>'
        f'<td class="num">{int(s["open_listings"])}</td>'
        f'<td class="num">{int(s["passed_prefilter_ranked"])}</td>'
        f'<td class="num">{int(s["ai_eligible_or_unclear"])}</td>'
        f'<td class="num">{int(s["approved_count"])}</td>'
        f'<td class="mono muted">{_esc(_fmt_ts(s["last_scanned_at"]))}</td>'
        "</tr>"
        for s in stats["sources"]
    )

    app_rows_html = "".join(
        "<tr>"
        f'<td class="num mono">{int(a["job_id"])}</td>'
        f'<td><strong>{_esc(a["company"])}</strong><br><small class="muted">{_esc(a["title"])}</small></td>'
        f'<td class="num"><span class="tier-pill tier-{_esc(a["tier"])}">{_esc(a["tier"])}</span></td>'
        f'<td>{_esc(a["verdict"])}</td>'
        f'<td>{_status_badge_html(str(a["status"]))}</td>'
        f'{_render_app_reason_cell(a)}'
        f'<td class="mono muted small-cell">{_esc(a["path"])}</td>'
        f'<td><a class="link" href="{_esc(a["apply_url"])}" target="_blank" rel="noopener">Open Listing</a></td>'
        "</tr>"
        for a in stats["applications"]
    ) or '<tr><td colspan="8" class="muted center">No exported cover letters yet.</td></tr>'

    rejected_list = list(stats.get("rejected_jobs") or [])
    reject_rows_html = "".join(
        f'<tr class="reject-row" data-stage="{_esc(rj.get("stage") or "")}">'
        f'<td class="num mono">{int(rj["job_id"])}</td>'
        f'<td><strong>{_esc(rj["company"])}</strong><br><small class="muted">{_esc(rj["title"])}</small></td>'
        f'<td class="num"><span class="tier-pill tier-{_esc(rj["tier"])}">{_esc(rj["tier"])}</span></td>'
        f'<td>{_render_reject_stage_badge(str(rj.get("stage") or ""), str(rj.get("stage_label") or "Rejected"))}</td>'
        f'<td class="reason-cell" title="{_esc(rj.get("reason") or "")}">'
        f'<div class="reason-main">{_esc(_clip_reason(rj.get("reason") or "—", 160))}</div></td>'
        f'<td class="muted small-cell" title="{_esc(rj.get("quote") or "")}">'
        f'{_esc(_clip_reason(rj.get("quote") or "—", 120))}</td>'
        f'<td><a class="link" href="{_esc(rj["apply_url"])}" target="_blank" rel="noopener">Open Listing</a></td>'
        "</tr>"
        for rj in rejected_list
    ) or '<tr><td colspan="7" class="muted center">No rejected or screened-out jobs yet.</td></tr>'

    run_rows_html = "".join(
        "<tr>"
        f'<td class="num mono">#{int(r["id"])}</td>'
        f'<td class="mono">{_esc(_fmt_ts(r["started_at"]))}</td>'
        f'<td class="mono">{_esc(_fmt_ts(r["ended_at"]))}</td>'
        f'<td class="mono">{_esc(r["mode"])}</td>'
        f'<td>{_status_badge_html(str(r["status"]))}</td>'
        f'<td class="muted small-cell">{_esc(_summarize_run_result(r))}</td>'
        "</tr>"
        for r in stats["recent_runs"]
    ) or '<tr><td colspan="6" class="muted center">No pipeline runs recorded yet.</td></tr>'

    return f"""<!DOCTYPE html>
<html lang="en" dir="ltr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>ZYREN JobPilot — Live Dashboard</title>
<style>
  :root {{
    --bg: #0f1218;
    --panel: #171b24;
    --border: #272d3d;
    --text: #eef2ff;
    --muted: #98a2b3;
    --accent: #ff6d5a;
    --ok: #22c55e;
    --warn: #f59e0b;
    --err: #ef4444;
    --info: #38bdf8;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 24px;
    background: var(--bg);
    color: var(--text);
    font-family: system-ui, -apple-system, "Segoe UI", Tahoma, Arial, sans-serif;
    line-height: 1.5;
  }}
  .container {{ max-width: 1440px; margin: 0 auto; }}
  .topbar {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 18px;
  }}
  .title-block h1 {{ margin: 0 0 4px 0; font-size: 1.5rem; }}
  .subtitle {{ color: var(--muted); font-size: 0.9rem; display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }}
  .btn {{
    background: var(--accent);
    color: #fff;
    border: 0;
    border-radius: 8px;
    padding: 8px 14px;
    cursor: pointer;
    font-weight: 600;
    text-decoration: none;
    font-size: 0.9rem;
  }}
  .btn-secondary {{
    background: var(--panel);
    color: var(--text);
    border: 1px solid var(--border);
  }}
  .banner {{
    padding: 12px 16px;
    border-radius: 10px;
    margin-bottom: 18px;
    border: 1px solid var(--warn);
    background: rgba(245, 158, 11, 0.12);
  }}
  .grid-kpi {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    gap: 12px;
    margin-bottom: 20px;
  }}
  .card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px;
  }}
  .kpi-label {{ color: var(--muted); font-size: 0.85rem; margin-bottom: 6px; }}
  .kpi-val {{ font-size: 1.75rem; font-weight: 700; line-height: 1.2; }}
  .kpi-sub {{ color: var(--muted); font-size: 0.8rem; margin-top: 6px; }}
  .section {{ margin-bottom: 22px; }}
  .section-title {{ font-size: 1.1rem; margin: 0 0 12px 0; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; }}
  .tier-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 12px;
  }}
  .origins-wrap {{ display: flex; flex-wrap: wrap; gap: 8px; }}
  .origin-pill {{
    background: #121620;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 7px 12px;
    display: flex;
    gap: 10px;
    align-items: center;
  }}
  .origin-name {{ font-weight: 700; color: var(--info); font-family: monospace; }}
  .origin-nums {{ color: var(--muted); font-size: 0.85rem; }}
  .toolbar {{ display: flex; flex-wrap: wrap; gap: 12px; align-items: center; margin-bottom: 10px; }}
  input[type="search"], select.filter-select {{
    background: #121620;
    border: 1px solid var(--border);
    color: var(--text);
    border-radius: 8px;
    padding: 8px 12px;
    min-width: 240px;
  }}
  select.filter-select {{ min-width: 170px; cursor: pointer; }}
  .table-wrap {{ overflow-x: auto; border: 1px solid var(--border); border-radius: 10px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.9rem; }}
  th, td {{ padding: 10px 12px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top; }}
  th {{ background: #121620; color: var(--muted); font-weight: 600; position: sticky; top: 0; }}
  tr:hover td {{ background: rgba(255, 255, 255, 0.02); }}
  .num {{ text-align: center; font-variant-numeric: tabular-nums; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 0.82rem; }}
  .muted {{ color: var(--muted); }}
  .small-cell {{ max-width: 340px; word-break: break-word; font-size: 0.8rem; }}
  .reason-cell {{ max-width: 340px; min-width: 220px; font-size: 0.82rem; line-height: 1.38; }}
  .reason-main {{ color: var(--text); word-break: break-word; }}
  .reason-sub {{ margin-top: 3px; font-size: 0.78rem; word-break: break-word; }}
  .center {{ text-align: center; padding: 20px; }}
  .badge {{
    display: inline-block;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    white-space: nowrap;
  }}
  .badge-ok {{ background: rgba(34, 197, 94, 0.16); color: #86efac; }}
  .badge-warn {{ background: rgba(245, 158, 11, 0.18); color: #fcd34d; }}
  .badge-err {{ background: rgba(239, 68, 68, 0.18); color: #fca5a5; }}
  .badge-info {{ background: rgba(56, 189, 248, 0.16); color: #7dd3fc; }}
  .badge-muted {{ background: rgba(152, 162, 179, 0.16); color: #cbd5e1; }}
  .tier-pill {{
    display: inline-block;
    min-width: 28px;
    padding: 2px 8px;
    border-radius: 6px;
    font-weight: 700;
  }}
  .tier-A {{ background: rgba(34, 197, 94, 0.22); color: #86efac; }}
  .tier-B {{ background: rgba(56, 189, 248, 0.22); color: #7dd3fc; }}
  .tier-C {{ background: rgba(245, 158, 11, 0.22); color: #fcd34d; }}
  .link {{ color: #7dd3fc; text-decoration: none; }}
  .link:hover {{ text-decoration: underline; }}
  .mode-bar {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 14px 16px;
    margin-bottom: 18px;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
  }}
  .mode-title {{ font-weight: 700; font-size: 0.95rem; margin-bottom: 2px; }}
  .mode-desc {{ color: var(--muted); font-size: 0.84rem; }}
  .mode-buttons {{ display: flex; flex-wrap: wrap; gap: 8px; }}
  .mode-btn {{
    background: #121620;
    color: var(--muted);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 8px 13px;
    font-size: 0.85rem;
    font-weight: 600;
    cursor: pointer;
    transition: border-color 0.15s, background 0.15s, color 0.15s;
  }}
  .mode-btn:hover:not(:disabled) {{ border-color: var(--info); color: var(--text); }}
  .mode-btn.active {{
    background: rgba(56, 189, 248, 0.16);
    border-color: var(--info);
    color: #e0f2fe;
  }}
  .mode-btn.active[data-mode="auto_smart"] {{
    background: rgba(34, 197, 94, 0.18);
    border-color: var(--ok);
    color: #dcfce7;
  }}
  .mode-btn.active[data-mode="auto_full"] {{
    background: rgba(245, 158, 11, 0.18);
    border-color: var(--warn);
    color: #fef3c7;
  }}
  .mode-btn:disabled {{ opacity: 0.6; cursor: wait; }}
</style>
</head>
<body>
<div class="container">
  <div class="topbar">
    <div class="title-block">
      <h1>ZYREN JobPilot — Live Dashboard</h1>
      <div class="subtitle">
        <span id="lastUpdatedText">Last updated: <code class="mono">{_esc(_fmt_ts(stats["generated_at_utc"]))} UTC</code></span>
        <span>·</span>
        <span id="capBadgeSlot">{cap_badge}</span>
        {mode_badge}
      </div>
    </div>
    <div class="controls">
      <label style="font-size:0.88rem;cursor:pointer;">
        <input type="checkbox" id="autoRefresh"> Auto-refresh (30s)
      </label>
      <span id="refreshStatus" class="muted" style="font-size:0.8rem;"></span>
      <a class="btn" id="refreshNowBtn" href="?format=html" onclick="refreshDashboard(); return false;">Refresh Now</a>
      <a class="btn btn-secondary" href="?format=json" target="_blank">View JSON</a>
    </div>
  </div>

  <div class="mode-bar">
    <div>
      <div class="mode-title">Pipeline Execution Mode (1-Click Switch)</div>
      <div class="mode-desc" id="modeStatusText">{_esc(mode_desc)}</div>
    </div>
    <div class="mode-buttons">
      <button type="button" class="mode-btn{' active' if mode_profile == 'approval' else ''}" data-mode="approval" aria-pressed="{'true' if mode_profile == 'approval' else 'false'}" onclick="setPipelineMode('approval')">Approval (Gmail All)</button>
      <button type="button" class="mode-btn{' active' if mode_profile == 'auto_smart' else ''}" data-mode="auto_smart" aria-pressed="{'true' if mode_profile == 'auto_smart' else 'false'}" onclick="setPipelineMode('auto_smart')">Auto Smart</button>
      <button type="button" class="mode-btn{' active' if mode_profile == 'auto_full' else ''}" data-mode="auto_full" aria-pressed="{'true' if mode_profile == 'auto_full' else 'false'}" onclick="setPipelineMode('auto_full')">Auto Full (No Gmail)</button>
    </div>
  </div>

  <div id="dashboardContent">
  {active_banner}

  <div class="grid-kpi">
    <div class="card">
      <div class="kpi-label">Total Jobs Pulled</div>
      <div class="kpi-val">{ov["total_jobs"]}</div>
      <div class="kpi-sub">Open: {ov["open_jobs"]} · Closed/Expired: {ov["closed_or_expired"]}</div>
    </div>
    <div class="card">
      <div class="kpi-label">Ranked Candidates (Passed Stage 0)</div>
      <div class="kpi-val">{ov["ranked_total"]}</div>
      <div class="kpi-sub">Early Stage-0 Rejected: {ov["prefilter_rejected"]}</div>
    </div>
    <div class="card">
      <div class="kpi-label">AI Evaluated</div>
      <div class="kpi-val">{ov["ai_evaluated_total"]}</div>
      <div class="kpi-sub">Eligible: {ov["ai_eligible"]} · Ineligible: {ov["ai_ineligible"]} · Unclear: {ov["ai_unclear"]}</div>
      <div class="kpi-sub">Decision Gate ({_esc(ov["decision_gate"]["model"])}): {ov["decision_gate"]["evaluated_total"]} · Req: {ov["decision_gate"]["today_requests"]}/{ov["decision_gate"]["daily_request_cap"]}</div>
    </div>
    <div class="card">
      <div class="kpi-label">Pending AI Queue</div>
      <div class="kpi-val">{ov["pending_ai_total"]}</div>
      <div class="kpi-sub">Tier A: {pend_t["A"]} · Tier B: {pend_t["B"]} · Tier C: {pend_t["C"]}</div>
    </div>
    <div class="card">
      <div class="kpi-label">Approved Applications</div>
      <div class="kpi-val">{outs["approved"]}</div>
      <div class="kpi-sub">Pending Approval: {outs["pending_approval"]} · Auto Ready: {outs["auto_ready"]}</div>
    </div>
    <div class="card">
      <div class="kpi-label">Declined &amp; Blocked</div>
      <div class="kpi-val">{outs["rejected"] + outs["blocked"]}</div>
      <div class="kpi-sub">Declined: {outs["rejected"]} · Review Blocked: {outs["blocked"]}</div>
    </div>
  </div>

  <div class="card section">
    <h2 class="section-title">Tier Breakdown &amp; Output Folders</h2>
    <div class="tier-grid">
      <div class="card" style="background:#121620;">
        <div class="kpi-label"><span class="tier-pill tier-A">Tier A</span> Top Match</div>
        <div class="kpi-val">{tiers_t["A"]}</div>
        <div class="kpi-sub">Pending AI: {pend_t["A"]} · Folders in <code>out/Tier_A</code>: {folders["Tier_A"]}</div>
      </div>
      <div class="card" style="background:#121620;">
        <div class="kpi-label"><span class="tier-pill tier-B">Tier B</span> Strong Match</div>
        <div class="kpi-val">{tiers_t["B"]}</div>
        <div class="kpi-sub">Pending AI: {pend_t["B"]} · Folders in <code>out/Tier_B</code>: {folders["Tier_B"]}</div>
      </div>
      <div class="card" style="background:#121620;">
        <div class="kpi-label"><span class="tier-pill tier-C">Tier C</span> Moderate Match</div>
        <div class="kpi-val">{tiers_t["C"]}</div>
        <div class="kpi-sub">Pending AI: {pend_t["C"]} · Folders in <code>out/Tier_C</code>: {folders["Tier_C"]}</div>
      </div>
      <div class="card" style="background:#121620;">
        <div class="kpi-label">Today's AI Calls ({_esc(spend["utc_date"])})</div>
        <div class="kpi-val">{spend["ai_passes"]}</div>
        <div class="kpi-sub">LLM Calls: {spend["llm_calls"]} · Retrieval: {spend["retrieval_calls"]} · Spend: ${spend["spend_usd"]:.4f}</div>
      </div>
    </div>
  </div>

  <div class="card section">
    <h2 class="section-title">Summary by Platform ({len(stats["origins"])} platforms)</h2>
    <div class="origins-wrap">{origin_pills}</div>
  </div>

  <div class="card section">
    <h2 class="section-title">Per-Site / Job Board Breakdown ({len(stats["sources"])} sources)</h2>
    <div class="toolbar">
      <input type="search" id="sourceFilter" placeholder="Filter by site ID or platform..." oninput="filterSources()">
      <label style="font-size:0.88rem;cursor:pointer;">
        <input type="checkbox" id="hideZero" onchange="filterSources()"> Hide sources with 0 jobs
      </label>
    </div>
    <div class="table-wrap" style="max-height: 440px; overflow-y: auto;">
      <table>
        <thead>
          <tr>
            <th>Source / Board</th>
            <th>Kind</th>
            <th class="num">Pulled</th>
            <th class="num">Open</th>
            <th class="num">Ranked</th>
            <th class="num">Eligible / Unclear</th>
            <th class="num">Approved</th>
            <th>Last Scanned</th>
          </tr>
        </thead>
        <tbody id="sourcesBody">{source_rows_html}</tbody>
      </table>
    </div>
  </div>

  <div class="card section">
    <h2 class="section-title">Exported Cover Letters &amp; Applications ({outs["total"]})</h2>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th class="num">ID</th>
            <th>Company &amp; Role</th>
            <th class="num">Tier</th>
            <th>AI Verdict</th>
            <th>Status</th>
            <th>Reason</th>
            <th>Bundle Path</th>
            <th>Apply Link</th>
          </tr>
        </thead>
        <tbody>{app_rows_html}</tbody>
      </table>
    </div>
  </div>

  <div class="card section">
    <h2 class="section-title">Screened Out &amp; Rejected Jobs (AI: {ov["ai_ineligible"]} · Pre-Filter: {ov["prefilter_rejected"]} — latest {len(rejected_list)})</h2>
    <div class="toolbar">
      <input type="search" id="rejectFilter" placeholder="Filter by company, title, or reason..." oninput="filterRejections()">
      <select id="rejectStageFilter" class="filter-select" onchange="filterRejections()">
        <option value="">All Rejection Stages</option>
        <option value="ai">AI Eligibility Only</option>
        <option value="decision">Decision Gate Only</option>
        <option value="stage0">Stage 0 Pre-Filter Only</option>
      </select>
    </div>
    <div class="table-wrap" style="max-height: 440px; overflow-y: auto;">
      <table>
        <thead>
          <tr>
            <th class="num">ID</th>
            <th>Company &amp; Role</th>
            <th class="num">Tier</th>
            <th>Stage</th>
            <th>Reason</th>
            <th>Posting Quote</th>
            <th>Apply Link</th>
          </tr>
        </thead>
        <tbody id="rejectsBody">{reject_rows_html}</tbody>
      </table>
    </div>
  </div>

  <div class="card section">
    <h2 class="section-title">Recent Pipeline Runs ({len(stats["recent_runs"])})</h2>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th class="num">Run</th>
            <th>Started</th>
            <th>Ended</th>
            <th>Mode</th>
            <th>Status</th>
            <th>Summary</th>
          </tr>
        </thead>
        <tbody>{run_rows_html}</tbody>
      </table>
    </div>
  </div>
  </div>
</div>

<script>
  const MODE_UI_META = {{
    approval: {{
      label: 'Approval Mode',
      cls: 'badge badge-info',
      desc: 'Approval Mode active: every exported cover letter pauses on Gmail.'
    }},
    auto_smart: {{
      label: 'Auto Smart',
      cls: 'badge badge-ok',
      desc: 'Auto Smart active: clean ELIGIBLE letters skip Gmail (auto_ready); flagged or UNCLEAR letters pause on Gmail.'
    }},
    auto_full: {{
      label: 'Auto Full (No Gmail)',
      cls: 'badge badge-warn',
      desc: 'Auto Full active: zero Gmail pauses — all passing cover letters save as auto_ready.'
    }}
  }};

  const cb = document.getElementById('autoRefresh');
  const refreshStatus = document.getElementById('refreshStatus');
  const refreshNowBtn = document.getElementById('refreshNowBtn');

  function safeStorageGet(k) {{
    try {{ return sessionStorage.getItem(k); }} catch (_e) {{}}
    try {{ return localStorage.getItem(k); }} catch (_e) {{}}
    return null;
  }}

  function safeStorageSet(k, v) {{
    try {{ sessionStorage.setItem(k, v); }} catch (_e) {{}}
    try {{ localStorage.setItem(k, v); }} catch (_e) {{}}
  }}

  let initialAuto = false;
  try {{
    const sp = new URLSearchParams(location.search);
    if (sp.get('auto_refresh') === '1') initialAuto = true;
    else if (sp.get('auto_refresh') === '0') initialAuto = false;
    else initialAuto = safeStorageGet('jobpilot_auto_refresh') === '1';
  }} catch (_e) {{
    initialAuto = safeStorageGet('jobpilot_auto_refresh') === '1';
  }}
  cb.checked = initialAuto;

  function syncAutoRefreshUrl() {{
    const flag = cb.checked ? '1' : '0';
    safeStorageSet('jobpilot_auto_refresh', flag);
    if (refreshNowBtn) {{
      refreshNowBtn.href = cb.checked ? '?format=html&auto_refresh=1' : '?format=html';
    }}
    try {{
      const cleanUrl = new URL(location.href);
      cleanUrl.searchParams.delete('set_mode');
      if (!cleanUrl.searchParams.has('format')) cleanUrl.searchParams.set('format', 'html');
      if (cb.checked) cleanUrl.searchParams.set('auto_refresh', '1');
      else cleanUrl.searchParams.delete('auto_refresh');
      history.replaceState(null, '', cleanUrl.pathname + cleanUrl.search);
    }} catch (_e) {{}}
  }}

  const BASE_POLL_MS = 30000;
  const ERROR_POLL_MS = 60000;
  let timer = null;
  let isRefreshing = false;
  let nextPollMs = BASE_POLL_MS;
  let pausedWhileHidden = false;
  let lastRefreshAt = Date.now();

  function scheduleNextTick(overrideDelayMs) {{
    if (timer) {{ clearTimeout(timer); timer = null; }}
    if (!cb.checked) {{
      pausedWhileHidden = false;
      return;
    }}
    if (document.hidden) {{
      pausedWhileHidden = true;
      if (refreshStatus) refreshStatus.textContent = 'Auto-refresh paused (tab hidden)';
      return;
    }}
    pausedWhileHidden = false;
    const delayMs = typeof overrideDelayMs === 'number' ? Math.max(250, overrideDelayMs) : nextPollMs;
    timer = setTimeout(() => {{ refreshDashboard(); }}, delayMs);
  }}

  function applyModeUiState(activeProfile) {{
    const meta = MODE_UI_META[activeProfile] || MODE_UI_META.approval;
    const badgeEl = document.getElementById('topModeBadge');
    const statusEl = document.getElementById('modeStatusText');
    document.querySelectorAll('.mode-btn').forEach((b) => {{
      const isOn = b.dataset.mode === activeProfile;
      b.classList.toggle('active', isOn);
      b.setAttribute('aria-pressed', isOn ? 'true' : 'false');
    }});
    if (badgeEl) {{
      badgeEl.className = meta.cls;
      badgeEl.textContent = meta.label;
    }}
    if (statusEl) statusEl.textContent = meta.desc;
  }}

  function filterSources() {{
    const filterEl = document.getElementById('sourceFilter');
    const hideEl = document.getElementById('hideZero');
    const q = (filterEl ? filterEl.value : '').toLowerCase();
    const hideZero = hideEl ? hideEl.checked : false;
    for (const tr of document.querySelectorAll('#sourcesBody tr.source-row')) {{
      const txt = tr.textContent.toLowerCase();
      const cnt = Number(tr.dataset.count || '0');
      const okQ = !q || txt.includes(q);
      const okZ = !hideZero || cnt > 0;
      tr.style.display = (okQ && okZ) ? '' : 'none';
    }}
  }}

  function filterRejections() {{
    const filterEl = document.getElementById('rejectFilter');
    const stageEl = document.getElementById('rejectStageFilter');
    const q = (filterEl ? filterEl.value : '').toLowerCase();
    const stage = stageEl ? stageEl.value : '';
    for (const tr of document.querySelectorAll('#rejectsBody tr.reject-row')) {{
      const txt = tr.textContent.toLowerCase();
      const rowStage = tr.dataset.stage || '';
      const okQ = !q || txt.includes(q);
      const okS = !stage || rowStage === stage;
      tr.style.display = (okQ && okS) ? '' : 'none';
    }}
  }}

  async function refreshDashboard() {{
    if (isRefreshing) return false;
    if (document.hidden) {{
      scheduleNextTick();
      return false;
    }}
    isRefreshing = true;
    if (timer) {{ clearTimeout(timer); timer = null; }}
    if (refreshStatus) refreshStatus.textContent = 'Refreshing...';

    const prevFilterEl = document.getElementById('sourceFilter');
    const prevHideEl = document.getElementById('hideZero');
    const prevQuery = prevFilterEl ? prevFilterEl.value : '';
    const prevHide = prevHideEl ? prevHideEl.checked : false;
    const prevRejectEl = document.getElementById('rejectFilter');
    const prevRejectStageEl = document.getElementById('rejectStageFilter');
    const prevRejectQuery = prevRejectEl ? prevRejectEl.value : '';
    const prevRejectStage = prevRejectStageEl ? prevRejectStageEl.value : '';
    const activeEl = document.activeElement;
    const focusedId = activeEl && (activeEl === prevFilterEl || activeEl === prevRejectEl) ? activeEl.id : null;
    const selStart = focusedId && typeof activeEl.selectionStart === 'number' ? activeEl.selectionStart : null;

    try {{
      const resp = await fetch('?format=html&_ts=' + Date.now(), {{
        cache: 'no-store',
        credentials: 'omit'
      }});
      if (!resp.ok) throw new Error('HTTP ' + resp.status);
      const htmlText = await resp.text();
      const doc = new DOMParser().parseFromString(htmlText, 'text/html');
      const newContent = doc.getElementById('dashboardContent');
      const curContent = document.getElementById('dashboardContent');
      if (!newContent || !curContent) throw new Error('Invalid dashboard response');

      curContent.innerHTML = newContent.innerHTML;

      const newTs = doc.getElementById('lastUpdatedText');
      const curTs = document.getElementById('lastUpdatedText');
      if (newTs && curTs) curTs.innerHTML = newTs.innerHTML;

      const newCap = doc.getElementById('capBadgeSlot');
      const curCap = document.getElementById('capBadgeSlot');
      if (newCap && curCap) curCap.innerHTML = newCap.innerHTML;

      const newActiveBtn = doc.querySelector('.mode-btn.active');
      if (newActiveBtn && newActiveBtn.dataset.mode) {{
        applyModeUiState(newActiveBtn.dataset.mode);
      }}

      const newFilterEl = document.getElementById('sourceFilter');
      const newHideEl = document.getElementById('hideZero');
      if (newFilterEl) newFilterEl.value = prevQuery;
      if (newHideEl) newHideEl.checked = prevHide;
      if (prevQuery || prevHide) filterSources();

      const newRejectEl = document.getElementById('rejectFilter');
      const newRejectStageEl = document.getElementById('rejectStageFilter');
      if (newRejectEl) newRejectEl.value = prevRejectQuery;
      if (newRejectStageEl) newRejectStageEl.value = prevRejectStage;
      if (prevRejectQuery || prevRejectStage) filterRejections();

      if (focusedId) {{
        const refocusEl = document.getElementById(focusedId);
        if (refocusEl) {{
          refocusEl.focus();
          if (selStart !== null) refocusEl.setSelectionRange(selStart, selStart);
        }}
      }}

      nextPollMs = BASE_POLL_MS;
      lastRefreshAt = Date.now();
      if (refreshStatus) {{
        const nowStr = new Date().toISOString().slice(11, 19);
        refreshStatus.textContent = 'Updated ' + nowStr + ' UTC';
      }}
    }} catch (err) {{
      nextPollMs = ERROR_POLL_MS;
      if (refreshStatus) refreshStatus.textContent = 'Refresh failed: ' + err.message;
      if (!cb.checked) {{
        window.location.href = '?format=html';
      }}
    }} finally {{
      isRefreshing = false;
      scheduleNextTick();
    }}
    return false;
  }}

  cb.addEventListener('change', () => {{
    syncAutoRefreshUrl();
    nextPollMs = BASE_POLL_MS;
    if (refreshStatus) refreshStatus.textContent = cb.checked ? 'Auto-refresh ON (30s)' : '';
    scheduleNextTick();
  }});
  document.addEventListener('visibilitychange', () => {{
    if (!cb.checked) return;
    if (document.hidden) {{
      scheduleNextTick();
      return;
    }}
    const elapsed = Date.now() - lastRefreshAt;
    if (pausedWhileHidden && elapsed >= BASE_POLL_MS) {{
      refreshDashboard();
    }} else {{
      if (refreshStatus) refreshStatus.textContent = 'Auto-refresh ON (30s)';
      scheduleNextTick(Math.max(500, BASE_POLL_MS - elapsed));
    }}
  }});
  syncAutoRefreshUrl();
  if (cb.checked && refreshStatus) refreshStatus.textContent = document.hidden ? 'Auto-refresh paused (tab hidden)' : 'Auto-refresh ON (30s)';
  scheduleNextTick();

  async function setPipelineMode(profile) {{
    const statusEl = document.getElementById('modeStatusText');
    const btns = document.querySelectorAll('.mode-btn');
    btns.forEach((b) => {{ b.disabled = true; }});
    if (statusEl) statusEl.textContent = 'Saving pipeline mode...';
    try {{
      const resp = await fetch('?format=json&set_mode=' + encodeURIComponent(profile), {{
        cache: 'no-store',
        credentials: 'omit'
      }});
      if (!resp.ok) throw new Error('HTTP ' + resp.status);
      const data = await resp.json();
      const active = (data && data.overview && data.overview.caps_config && data.overview.caps_config.modeProfile) || profile;
      btns.forEach((b) => {{ b.disabled = false; }});
      applyModeUiState(active);
    }} catch (err) {{
      btns.forEach((b) => {{ b.disabled = false; }});
      if (err && err.name === 'TypeError') {{
        window.location.href = '?format=html&set_mode=' + encodeURIComponent(profile) + (cb.checked ? '&auto_refresh=1' : '');
        return;
      }}
      if (statusEl) statusEl.textContent = 'Mode update failed: ' + err.message;
    }}
  }}
</script>
</body>
</html>"""


def _summarize_run_result(run_entry: dict[str, Any]) -> str:
    if run_entry.get("error"):
        return str(run_entry["error"])[:220]
    res = run_entry.get("summary") or {}
    if not res:
        return "—"
    if "processed" in res and "stage0_ingest" not in res:
        return (
            f"pulled={res.get('processed', 0)}, upserted={res.get('inserted_or_updated', 0)}, "
            f"prefilter_passed={res.get('prefilter_passed', 0)}"
        )
    parts: list[str] = []
    s0 = res.get("stage0_ingest") or {}
    if s0:
        parts.append(
            f"pulled={s0.get('processed', 0)} (boards_ran={s0.get('boards_executed', 0)}, cooldown_skipped={s0.get('boards_skipped_cooldown', 0)})"
        )
    s5 = res.get("stage5_eligibility") or {}
    if s5 and "processed_count" in s5:
        parts.append(f"ai_checked={s5.get('processed_count', 0)}")
    s6 = res.get("stage6_export") or {}
    if s6:
        parts.append(f"exported={s6.get('exported_count', 0)}, blocked={s6.get('blocked_count', 0)}")
    return " | ".join(parts) if parts else "completed"


def build_n8n_compact_summary(stats: dict[str, Any]) -> dict[str, Any]:
    """Return a clean English structured snapshot ideal for inspection inside an n8n node."""
    ov = stats["overview"]
    outs = ov["outputs"]
    caps = ov.get("caps_config") or {}
    return {
        "dashboard_url": "http://localhost:5678/webhook/jobpilot-dashboard",
        "generated_at_utc": stats["generated_at_utc"],
        "mode": caps.get("mode", "approval"),
        "pause_for_gmail": bool(caps.get("pauseForGmail", True)),
        "mode_profile": caps.get("modeProfile", "approval"),
        "active_run": stats["active_run"],
        "total_jobs_pulled": ov["total_jobs"],
        "open_jobs": ov["open_jobs"],
        "stage0_prefilter_rejected": ov["prefilter_rejected"],
        "ranked_by_tier": ov["tiers_total"],
        "pending_ai": {
            "total": ov["pending_ai_total"],
            "by_tier": ov["pending_ai_by_tier"],
        },
        "ai_results": {
            "evaluated": ov["ai_evaluated_total"],
            "eligible": ov["ai_eligible"],
            "ineligible": ov["ai_ineligible"],
            "unclear": ov["ai_unclear"],
        },
        "applications": outs,
        "output_folders": stats["tier_folders_on_disk"],
        "top_sources": [
            {
                "source": s["source_id"],
                "pulled": s["total_listings"],
                "open": s["open_listings"],
                "ranked": s["passed_prefilter_ranked"],
                "approved": s["approved_count"],
            }
            for s in stats["sources"]
            if int(s["total_listings"]) > 0
        ],
        "by_platform": stats["origins"],
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render ZYREN JobPilot live stats & dashboard")
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--settings-path", type=Path, default=DEFAULT_SETTINGS_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--format",
        choices=("json", "html", "n8n-summary"),
        default="json",
    )
    parser.add_argument(
        "--set-mode",
        choices=VALID_MODE_PROFILES,
        default=None,
        help="Persist pipeline execution profile into config/settings.json before rendering stats.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.set_mode:
        update_pipeline_mode(args.set_mode, settings_path=args.settings_path)
    stats = collect_dashboard_stats(
        db_path=args.db_path,
        settings_path=args.settings_path,
        out_dir=args.out_dir,
    )
    if args.format == "html":
        print(render_dashboard_html(stats))
    elif args.format == "n8n-summary":
        print(json.dumps(build_n8n_compact_summary(stats), indent=2, ensure_ascii=False))
    else:
        print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
