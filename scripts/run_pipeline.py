"""Unified Phase 10 pipeline orchestrator and approval recorder for ZYREN JobPilot."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import ctypes
import hashlib
import json
import logging
import os
import shutil
import signal
import sqlite3
import sys
import gc
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Iterator, Sequence

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

if __package__:
    from .common.envutil import get_gemini_api_key, get_secret
    from .common.filters import evaluate_hard_filters
    from .common.ledger import (
        DEFAULT_BACKUP_PATH,
        DEFAULT_DB_PATH,
        DEFAULT_FRESHNESS_DAYS,
        DEFAULT_TIMEZONE,
        backup_ledger,
        sqlite_state_fingerprint,
        connect,
        ensure_jobs_columns,
        ensure_outputs_columns,
        expire_stale_jobs,
        init_schema,
        resolve_stage6_policy,
        rolling_cutoff_day,
    )
else:
    _SCRIPTS_DIR = Path(__file__).resolve().parent
    if str(_SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS_DIR))

    from common.envutil import get_gemini_api_key, get_secret
    from common.filters import evaluate_hard_filters
    from common.ledger import (
        DEFAULT_BACKUP_PATH,
        DEFAULT_DB_PATH,
        DEFAULT_FRESHNESS_DAYS,
        DEFAULT_TIMEZONE,
        backup_ledger,
        sqlite_state_fingerprint,
        connect,
        ensure_jobs_columns,
        ensure_outputs_columns,
        expire_stale_jobs,
        init_schema,
        resolve_stage6_policy,
        rolling_cutoff_day,
    )

if TYPE_CHECKING:
    from common.models import ModelRouter

logger = logging.getLogger(__name__)

DEFAULT_SETTINGS_PATH: Final[Path] = Path("/workspace/config/settings.json")
DEFAULT_MODELS_PATH: Final[Path] = Path("/workspace/config/models.yaml")
DEFAULT_FACTS_JSON: Final[Path] = Path("/workspace/data/facts.json")
DEFAULT_TEMPLATE_MD: Final[Path] = Path("/workspace/template/cover-letter.template.md")
DEFAULT_TEMPLATE_DOCX: Final[Path] = Path("/workspace/template/cover_letter_template.docx")
DEFAULT_RULES_MD: Final[Path] = Path("/workspace/template/cover-letter.rules.md")
DEFAULT_OUT_DIR: Final[Path] = Path("/workspace/out")


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()

VALID_MODES: Final[frozenset[str]] = frozenset({"approval", "auto"})
VALID_DECISIONS: Final[frozenset[str]] = frozenset({"approved", "rejected"})
VALID_STAGES: Final[tuple[str, ...]] = ("ingest", "decision", "score", "rerank", "eligibility", "export")
STAGE_HANDOFF_STALE_SECONDS: Final[float] = 120.0
TERMINAL_OR_QUEUED_OUTPUT_STATUSES: Final[tuple[str, ...]] = (
    "approved",
    "rejected",
    "pending_approval",
    "auto_ready",
    "blocked",
)

_LOCATION_LABELS: Final[dict[str, str]] = {
    "onsite_allowed": "On-site / Hybrid (Allowed City)",
    "onsite_general": "On-site / Hybrid",
    "remote_allowed": "Remote (Allowed Region)",
    "remote_general": "Remote",
    "unspecified": "Unspecified",
    "excluded": "Excluded",
}


def _compute_facts_blob_hash(facts_list: Sequence[dict[str, Any]]) -> str:
    return hashlib.sha256(
        json.dumps(list(facts_list), sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def _format_job_labels(
    job: dict[str, Any], *, settings: dict[str, Any] | None = None
) -> tuple[str, str]:
    """Derive human-readable (location, employment_type) labels using Stage 0 filters."""
    pf = evaluate_hard_filters(job, settings=settings)
    loc_label = _LOCATION_LABELS.get(pf.location_mode, pf.location_mode or "Unspecified")
    emp_raw = str(pf.employment_kind or "unspecified").strip()
    emp_label = "Unspecified" if emp_raw.lower() == "unspecified" else emp_raw
    return loc_label, emp_label


def _format_gaps_summary(verdict: str, gaps: Sequence[dict[str, Any]]) -> str:
    """Build concise single-line gap summary for notifications and reports."""
    parts: list[str] = []
    if verdict == "UNCLEAR":
        parts.append("Eligibility UNCLEAR (human verification required)")
    for item in gaps:
        req = str(item.get("requirement") or "").strip()
        status = str(item.get("status") or "").strip()
        if req and status:
            parts.append(f"{req} [{status}]")
        elif req:
            parts.append(req)
        if len(parts) >= 5:
            break
    if not parts:
        return "None"
    if len(gaps) > 4:
        parts.append(f"+{len(gaps) - 4} more (see gaps.md)")
    return "; ".join(parts)


def _freshness_cutoff_day(settings: dict[str, Any]) -> str:
    """Resolve rolling freshness cutoff YYYY-MM-DD from settings."""
    cfg = settings.get("freshness", {}) or {}
    return rolling_cutoff_day(
        max_age_days=int(cfg.get("maxAgeDays", DEFAULT_FRESHNESS_DAYS)),
        tz_name=str(cfg.get("timezone", DEFAULT_TIMEZONE)),
    )


def _snapshot_needing_rerank_ids(
    db_path: Path,
    *,
    settings: dict[str, Any],
    facts_path: Path,
) -> tuple[int, str, set[int]]:
    """Capture open fresh job IDs missing Stage 3 ranking before Stage 2 touches rank_state."""
    if __package__:
        from .score_jobs import build_profile_query, load_confirmed_facts
    else:
        from score_jobs import build_profile_query, load_confirmed_facts

    cutoff_day = _freshness_cutoff_day(settings)
    conn = connect(db_path=db_path)
    try:
        ensure_jobs_columns(conn)
        expire_stale_jobs(conn, cutoff_day=cutoff_day)
        facts_ver, facts_list = load_confirmed_facts(conn, facts_path=facts_path)
        _, rank_fp = build_profile_query(facts_list, settings, facts_version=facts_ver)
        rows = conn.execute(
            """
            SELECT j.id
              FROM jobs j
              LEFT JOIN rank_state rs ON rs.job_id = j.id
             WHERE j.closed_at IS NULL
               AND (j.posted_day IS NULL OR j.posted_day = '' OR j.posted_day >= ?)
               AND (rs.job_id IS NULL OR rs.ranked_at IS NULL OR rs.rank_fingerprint != ?)
            """,
            (cutoff_day, rank_fp),
        ).fetchall()
        return facts_ver, rank_fp, {int(r["id"]) for r in rows}
    finally:
        conn.close()


def _dry_run_summary(
    *,
    effective_mode: str,
    board_filter: set[str] | None,
    max_jobs: int | None,
    db_path: Path,
    settings: dict[str, Any],
    facts_path: Path,
) -> dict[str, Any]:
    """Inspect current state read-only without mutating SQLite, backups, or out_dir."""
    if __package__:
        from .score_jobs import build_profile_query, load_confirmed_facts
    else:
        from score_jobs import build_profile_query, load_confirmed_facts

    facts_ver, facts_list = load_confirmed_facts(None, facts_path=facts_path)
    cutoff_day = _freshness_cutoff_day(settings)
    db_exists = db_path.exists()
    db_summary = {
        "open_jobs": 0,
        "needing_rerank": 0,
        "tier_ab_pending_eligibility": 0,
        "stage6_pending_export": 0,
        "pending_approval": 0,
    }
    if db_exists:
        conn = connect(db_path=db_path, require_wal=False)
        try:
            facts_ver, facts_list = load_confirmed_facts(conn, facts_path=facts_path)
            _, rank_fp = build_profile_query(facts_list, settings, facts_version=facts_ver)
            job_cols = {
                str(r[1]) for r in conn.execute("PRAGMA table_info(jobs)").fetchall()
            }
            fresh_pred = (
                "(j.posted_day IS NULL OR j.posted_day = '' OR j.posted_day >= ?)"
                if "posted_day" in job_cols
                else "1 = 1"
            )
            fresh_params: tuple[Any, ...] = (cutoff_day,) if "posted_day" in job_cols else ()
            open_jobs = int(
                conn.execute(
                    f"SELECT COUNT(*) FROM jobs j WHERE j.closed_at IS NULL AND {fresh_pred}",
                    fresh_params,
                ).fetchone()[0]
            )
            needing_rerank = int(
                conn.execute(
                    f"""
                    SELECT COUNT(*)
                      FROM jobs j
                      LEFT JOIN rank_state rs ON rs.job_id = j.id
                     WHERE j.closed_at IS NULL
                       AND {fresh_pred}
                       AND (rs.job_id IS NULL OR rs.ranked_at IS NULL OR rs.rank_fingerprint != ?)
                    """,
                    (*fresh_params, rank_fp),
                ).fetchone()[0]
            )
            eli_counts = conn.execute(
                f"""
                SELECT COALESCE(SUM(CASE WHEN rs.tier IN ('A', 'B') THEN 1 ELSE 0 END), 0),
                       COUNT(*)
                  FROM jobs j
                  JOIN rank_state rs ON rs.job_id = j.id
                  LEFT JOIN eligibility e ON e.job_id = j.id
                 WHERE j.closed_at IS NULL
                   AND {fresh_pred}
                   AND rs.tier IN ('A', 'B', 'C')
                   AND e.job_id IS NULL
                """,
                fresh_params,
            ).fetchone()
            pending_eli = int(eli_counts[0])
            all_tiers_pending_eli = int(eli_counts[1])
            out_cols = {
                str(r[1]) for r in conn.execute("PRAGMA table_info(outputs)").fetchall()
            }
            status_pred = (
                "COALESCE(o.status, '') NOT IN ('approved', 'rejected', 'pending_approval', 'auto_ready', 'blocked')"
                if "status" in out_cols
                else "1 = 1"
            )
            s6_tiers, s6_allow_unclear = resolve_stage6_policy(settings)
            s6_verdicts = ("ELIGIBLE", "UNCLEAR") if s6_allow_unclear else ("ELIGIBLE",)
            s6_verdict_placeholders = ", ".join("?" for _ in s6_verdicts)
            s6_tier_placeholders = ", ".join("?" for _ in s6_tiers)
            pending_s6 = int(
                conn.execute(
                    f"""
                    SELECT COUNT(*)
                      FROM jobs j
                      LEFT JOIN rank_state rs ON rs.job_id = j.id
                      JOIN eligibility e ON e.job_id = j.id
                      LEFT JOIN outputs o ON o.job_id = j.id AND o.kind = 'letter'
                     WHERE j.closed_at IS NULL
                       AND {fresh_pred}
                       AND e.verdict IN ({s6_verdict_placeholders})
                       AND COALESCE(rs.tier, 'C') IN ({s6_tier_placeholders})
                       AND (o.id IS NULL OR (o.included = 0 AND {status_pred}))
                    """,
                    (*fresh_params, *s6_verdicts, *s6_tiers),
                ).fetchone()[0]
            )
            pending_app = 0
            if "status" in out_cols:
                pending_app = int(
                    conn.execute(
                        f"""
                        SELECT COUNT(*)
                          FROM outputs o
                          JOIN jobs j ON j.id = o.job_id
                         WHERE o.kind = 'letter'
                           AND o.included = 1
                           AND o.status = 'pending_approval'
                           AND j.closed_at IS NULL
                           AND {fresh_pred}
                        """,
                        fresh_params,
                    ).fetchone()[0]
                )
            db_summary = {
                "open_jobs": open_jobs,
                "needing_rerank": needing_rerank,
                "decision_gate_pending": int(
                    conn.execute(
                        f"""
                        SELECT COUNT(*)
                          FROM jobs j
                          LEFT JOIN eligibility e ON e.job_id = j.id
                         WHERE j.closed_at IS NULL
                           AND {fresh_pred}
                           AND (
                               e.job_id IS NULL
                               OR (
                                   SUBSTR(COALESCE(e.fingerprint, ''), 1, 7) = 'stage0:'
                                   AND COALESCE(e.quote, '') != 'expired_or_closed'
                               )
                           )
                        """,
                        fresh_params,
                    ).fetchone()[0]
                ),
                "tier_ab_pending_eligibility": pending_eli,
                "all_tiers_pending_eligibility": all_tiers_pending_eli,
                "stage6_pending_export": pending_s6,
                "pending_approval": pending_app,
            }
        finally:
            conn.close()

    return {
        "ok": True,
        "dry_run": True,
        "mode": effective_mode,
        "pause_for_gmail": _resolve_pause_for_gmail(effective_mode, settings),
        "facts_version": facts_ver,
        "confirmed_facts_count": len(facts_list),
        "board_filter": sorted(board_filter) if board_filter else None,
        "max_jobs": max_jobs,
        "decision_gate_enabled": bool((settings.get("decisionGate") or {}).get("enabled", False)),
        "approval_email_configured": bool(get_secret("APPROVAL_EMAIL")),
        "nvidia_api_key_configured": bool(get_secret("NVIDIA_API_KEY")),
        "gemini_api_key_configured": bool(get_gemini_api_key()),
        "db_exists": db_exists,
        "db_summary": db_summary,
        "exported_bundles": [],
        "blocked_jobs": [],
    }


def _stage_marker_path(db_path: Path) -> Path:
    """Return path to the cross-node active stage marker alongside db_path."""
    return db_path.with_suffix(".pipeline.stage_run.json")


def _is_pid_alive(pid: int | None) -> bool:
    """Return True if process PID appears alive on the host/container."""
    if not pid or int(pid) <= 0:
        return False
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _write_stage_marker(
    db_path: Path,
    *,
    run_id: int,
    stage: str,
    in_flight: bool,
) -> None:
    """Persist lightweight staged-execution heartbeat alongside SQLite ledger."""
    marker = _stage_marker_path(db_path)
    marker.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": int(run_id),
        "stage": str(stage),
        "pid": os.getpid(),
        "in_flight": bool(in_flight),
        "updated_at_ts": time.time(),
    }
    marker.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def _clear_stage_marker(db_path: Path, *, run_id: int | None = None) -> None:
    """Remove staged-execution marker if unset or matching run_id."""
    marker = _stage_marker_path(db_path)
    if not marker.exists():
        return
    if run_id is not None:
        try:
            existing = json.loads(marker.read_text(encoding="utf-8"))
            if int(existing.get("run_id") or -1) != int(run_id):
                return
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass
    try:
        marker.unlink()
    except OSError:
        pass


def _read_active_stage_run_id(db_path: Path) -> int | None:
    """Return active staged run_id if another workflow execution is running or handing off between nodes."""
    marker = _stage_marker_path(db_path)
    if not marker.is_file() or not db_path.exists():
        return None
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
        active_id = int(data.get("run_id") or 0)
        in_flight = bool(data.get("in_flight", False))
        pid = int(data.get("pid") or 0)
        updated_ts = float(data.get("updated_at_ts") or 0.0)
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None
    if active_id <= 0:
        return None
    if in_flight:
        if not _is_pid_alive(pid):
            return None
    elif (time.time() - updated_ts) > STAGE_HANDOFF_STALE_SECONDS:
        return None
    conn = connect(db_path=db_path, require_wal=False)
    try:
        row = conn.execute("SELECT ended_at FROM runs WHERE id = ?", (active_id,)).fetchone()
        if row is not None and row["ended_at"] is None:
            return active_id
    finally:
        conn.close()
    return None


def _wait_for_active_stage_run(db_path: Path, *, wait_seconds: float = 0.0) -> None:
    """Wait up to wait_seconds for any live staged workflow execution before starting a new run."""
    deadline = time.monotonic() + max(0.0, float(wait_seconds))
    while True:
        active_id = _read_active_stage_run_id(db_path)
        if active_id is None:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"Another staged run_pipeline.py workflow execution (run_id={active_id}) is already active for {db_path}"
            )
        time.sleep(0.25)


def _load_run_state(db_path: Path, run_id: int) -> dict[str, Any]:
    """Load persisted incremental state dict from runs.result for run_id."""
    conn = connect(db_path=db_path)
    try:
        init_schema(conn)
        row = conn.execute(
            "SELECT id, mode, ended_at, result FROM runs WHERE id = ?",
            (int(run_id),),
        ).fetchone()
        if row is None:
            raise KeyError(f"Run id={run_id} not found in runs table")
        if row["ended_at"] is not None:
            raise RuntimeError(f"Run id={run_id} is already finalized (ended_at={row['ended_at']})")
        try:
            parsed = json.loads(str(row["result"] or "{}"))
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    finally:
        conn.close()


def _save_run_state(db_path: Path, run_id: int, state: dict[str, Any]) -> None:
    """Persist incremental staged result dict onto open runs.result without closing run_id."""
    conn = connect(db_path=db_path)
    try:
        with conn:
            conn.execute(
                "UPDATE runs SET result = ? WHERE id = ?",
                (json.dumps(state, ensure_ascii=False), int(run_id)),
            )
    finally:
        conn.close()


def _open_run_record(
    *,
    db_path: Path,
    mode: str,
) -> tuple[int, str]:
    """Initialize schema and insert a new row into the runs audit table."""
    started_at = utc_now_iso()
    conn = connect(db_path=db_path)
    try:
        init_schema(conn)
        with conn:
            cur = conn.execute(
                "INSERT INTO runs (started_at, mode) VALUES (?, ?)",
                (started_at, mode),
            )
            run_id = int(cur.lastrowid)
        return run_id, started_at
    finally:
        conn.close()


def _close_run_record(
    *,
    db_path: Path,
    backup_path: Path | None,
    run_id: int,
    result_payload: dict[str, Any] | None = None,
    error_text: str | None = None,
) -> str:
    """Finalize the runs audit row with ended_at, result/error, and refresh ledger backup."""
    ended_at = utc_now_iso()
    result_str = (
        json.dumps(result_payload, ensure_ascii=False)
        if result_payload is not None
        else None
    )
    conn = connect(db_path=db_path)
    try:
        ensure_outputs_columns(conn)
        with conn:
            conn.execute(
                """
                UPDATE runs
                   SET ended_at = ?,
                       result = ?,
                       error = ?
                 WHERE id = ?
                """,
                (ended_at, result_str, error_text, run_id),
            )
        if backup_path is not None:
            backup_ledger(conn, backup_path=backup_path)
        return ended_at
    finally:
        conn.close()


_resolve_stage6_policy = resolve_stage6_policy


def _load_stage6_candidates(
    conn: sqlite3.Connection,
    *,
    source_filter: set[str] | None = None,
    cutoff_day: str | None = None,
    tiers: Sequence[str] | None = None,
    allow_unclear: bool = True,
) -> list[dict[str, Any]]:
    """Fetch open fresh ELIGIBLE/(optional UNCLEAR) jobs ordered newest calendar day first."""
    effective_cutoff = cutoff_day or rolling_cutoff_day()
    normalized_tiers = tuple(
        str(t).strip().upper() for t in (tiers or ("A", "B", "C")) if str(t).strip()
    ) or ("A", "B", "C")
    tier_placeholders = ", ".join("?" for _ in normalized_tiers)
    verdicts = ("ELIGIBLE", "UNCLEAR") if allow_unclear else ("ELIGIBLE",)
    verdict_placeholders = ", ".join("?" for _ in verdicts)
    rows = conn.execute(
        f"""
        SELECT j.*,
               rs.tier,
               rs.score AS rank_score,
               e.verdict,
               e.quote AS eligibility_quote,
               e.requirements_json
          FROM jobs j
          LEFT JOIN rank_state rs ON rs.job_id = j.id
          JOIN eligibility e ON e.job_id = j.id
         WHERE j.closed_at IS NULL
           AND (j.posted_day IS NULL OR j.posted_day = '' OR j.posted_day >= ?)
           AND e.verdict IN ({verdict_placeholders})
           AND COALESCE(rs.tier, 'C') IN ({tier_placeholders})
           AND NOT EXISTS (
                 SELECT 1
                   FROM outputs o
                  WHERE o.job_id = j.id
                    AND o.kind = 'letter'
                    AND COALESCE(o.status, '') IN (
                        'approved',
                        'rejected',
                        'pending_approval',
                        'auto_ready',
                        'blocked'
                    )
               )
         ORDER BY CASE WHEN COALESCE(j.posted_day, '') != '' THEN 0 ELSE 1 END ASC,
                  j.posted_day DESC,
                  CASE WHEN e.verdict = 'ELIGIBLE' THEN 0 ELSE 1 END,
                  CASE COALESCE(rs.tier, 'C') WHEN 'A' THEN 0 WHEN 'B' THEN 1 ELSE 2 END,
                  COALESCE(rs.score, 0.0) DESC,
                  j.first_seen_at ASC,
                  j.id ASC
        """,
        (effective_cutoff, *verdicts, *normalized_tiers),
    ).fetchall()
    items = [dict(r) for r in rows]
    if not source_filter:
        return items

    allowed_ids = {
        int(r["job_id"])
        for r in conn.execute(
            f"""
            SELECT DISTINCT job_id
              FROM job_listings
             WHERE source_id IN ({','.join('?' for _ in source_filter)})
            """,
            tuple(sorted(source_filter)),
        ).fetchall()
    }
    return [
        item
        for item in items
        if int(item["id"]) in allowed_ids or str(item.get("origin") or "") in source_filter
    ]


def _extract_bundle_resume_meta(bundle_dir: Path, verdict: str) -> tuple[str, bool]:
    """Recover concise gaps_summary and same_family_degraded from an exported bundle directory."""
    same_family_degraded = False
    report_path = bundle_dir / "check_report.json"
    if report_path.is_file():
        try:
            report_obj = json.loads(report_path.read_text(encoding="utf-8"))
            if isinstance(report_obj, dict):
                same_family_degraded = bool(report_obj.get("same_family_degraded", False))
        except (OSError, json.JSONDecodeError):
            pass

    gaps: list[dict[str, str]] = []
    gaps_path = bundle_dir / "gaps.md"
    if gaps_path.is_file():
        try:
            in_gaps_section = False
            for raw_line in gaps_path.read_text(encoding="utf-8").splitlines():
                line = raw_line.strip()
                if line.startswith("## Missing Requirements"):
                    in_gaps_section = True
                    continue
                if line.startswith("## ") and in_gaps_section:
                    break
                if in_gaps_section and line.startswith("- **["):
                    after_sev = line.split("]**", 1)[-1].strip()
                    req = after_sev.split(" — ", 1)[0].strip()
                    if req:
                        gaps.append({"requirement": req, "status": "missing_or_unclear"})
        except OSError:
            pass

    if not gaps and verdict != "UNCLEAR":
        return "None", same_family_degraded
    return _format_gaps_summary(verdict, gaps), same_family_degraded


def _load_pending_approval_bundles(
    conn: sqlite3.Connection,
    *,
    source_filter: set[str] | None = None,
    cutoff_day: str | None = None,
) -> list[dict[str, Any]]:
    """Load already-exported pending_approval letter bundles present on disk, newest day first."""
    effective_cutoff = cutoff_day or rolling_cutoff_day()
    rows = conn.execute(
        """
        SELECT j.*,
               o.path AS output_path,
               o.status AS output_status,
               rs.tier,
               rs.score AS rank_score,
               e.verdict
          FROM outputs o
          JOIN jobs j ON j.id = o.job_id
          LEFT JOIN rank_state rs ON rs.job_id = j.id
          LEFT JOIN eligibility e ON e.job_id = j.id
         WHERE o.kind = 'letter'
           AND o.included = 1
           AND COALESCE(o.status, '') = 'pending_approval'
           AND j.closed_at IS NULL
           AND (j.posted_day IS NULL OR j.posted_day = '' OR j.posted_day >= ?)
         ORDER BY CASE WHEN COALESCE(j.posted_day, '') != '' THEN 0 ELSE 1 END ASC,
                  j.posted_day DESC,
                  CASE WHEN e.verdict = 'ELIGIBLE' THEN 0 ELSE 1 END,
                  CASE COALESCE(rs.tier, 'C') WHEN 'A' THEN 0 WHEN 'B' THEN 1 ELSE 2 END,
                  COALESCE(rs.score, 0.0) DESC,
                  j.first_seen_at ASC,
                  j.id ASC
        """,
        (effective_cutoff,),
    ).fetchall()
    items = [dict(r) for r in rows]
    if source_filter:
        allowed_ids = {
            int(r["job_id"])
            for r in conn.execute(
                f"""
                SELECT DISTINCT job_id
                  FROM job_listings
                 WHERE source_id IN ({','.join('?' for _ in source_filter)})
                """,
                tuple(sorted(source_filter)),
            ).fetchall()
        }
        items = [
            item
            for item in items
            if int(item["id"]) in allowed_ids or str(item.get("origin") or "") in source_filter
        ]

    bundles: list[dict[str, Any]] = []
    for item in items:
        raw_docx = str(item.get("output_path") or "").strip()
        if not raw_docx:
            continue
        docx_path = Path(raw_docx)
        if not docx_path.is_file():
            continue
        bundle_dir = docx_path.parent
        verdict = str(item.get("verdict") or "ELIGIBLE")
        gaps_summary, same_family_degraded = _extract_bundle_resume_meta(bundle_dir, verdict)
        location_label, employment_label = _format_job_labels(item)
        bundles.append(
            {
                "job_id": int(item["id"]),
                "title": str(item["title"]),
                "company": str(item["company"]),
                "location": location_label,
                "employment_type": employment_label,
                "tier": str(item.get("tier") or ""),
                "verdict": verdict,
                "approval_required": True,
                "review_recommended": True,
                "same_family_degraded": same_family_degraded,
                "status": "pending_approval",
                "bundle_dir": str(bundle_dir),
                "docx_path": str(docx_path),
                "gaps_summary": gaps_summary,
                "apply_url": str(item["apply_url"]),
            }
        )
    return bundles


def _set_output_status(conn: sqlite3.Connection, job_id: int, status: str) -> None:
    """Update outputs.status for a processed job's letter record."""
    with conn:
        conn.execute(
            "UPDATE outputs SET status = ? WHERE job_id = ? AND kind = 'letter'",
            (status, job_id),
        )


BACKUP_CHECKPOINT_INTERVAL_SEC: Final[float] = 900.0


def _resolve_stage_backup_path(
    backup_path: Path | None, scratch_dir: Path | None = None
) -> Path | None:
    """Return explicit backup path (stage helpers honor None without falling back to default)."""
    _ = scratch_dir
    return backup_path


class _StageBackupCheckpointer:
    """Bounded-frequency SQLite backup checkpointer keyed by WAL/SHM state mutations."""

    def __init__(
        self,
        *,
        db_path: Path,
        backup_path: Path | None,
        interval_sec: float = BACKUP_CHECKPOINT_INTERVAL_SEC,
    ) -> None:
        self.db_path = db_path
        self.backup_path = backup_path
        self.interval_sec = max(0.0, float(interval_sec))
        self._last_fingerprint: tuple[object, ...] | None = (
            sqlite_state_fingerprint(db_path) if backup_path is not None else None
        )
        self._last_backup_at: float = time.monotonic()

    def maybe_checkpoint(
        self,
        *,
        conn: sqlite3.Connection | None = None,
        force: bool = False,
    ) -> bool:
        if self.backup_path is None:
            return False
        current_fp = sqlite_state_fingerprint(self.db_path)
        if current_fp == self._last_fingerprint:
            return False
        now = time.monotonic()
        if not force and (now - self._last_backup_at) < self.interval_sec:
            return False
        if conn is not None:
            backup_ledger(conn, backup_path=self.backup_path)
        else:
            local_conn = connect(db_path=self.db_path)
            try:
                backup_ledger(local_conn, backup_path=self.backup_path)
            finally:
                local_conn.close()
        self._last_fingerprint = sqlite_state_fingerprint(self.db_path)
        self._last_backup_at = time.monotonic()
        return True


def _execute_stage6_and_export(
    *,
    db_path: Path,
    out_dir: Path,
    stage_backup_path: Path | None = None,
    backup_checkpointer: _StageBackupCheckpointer | None = None,
    settings: dict[str, Any],
    effective_mode: str,
    facts_path: Path,
    models_path: Path,
    template_md_path: Path,
    template_docx_path: Path,
    rules_md_path: Path,
    settings_path: Path,
    max_jobs: int | None,
    board_filter: set[str] | None,
    router: ModelRouter,
    tiers: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run Stage 6 drafting, Gate 1/2 checks, and atomic 4-artifact export for eligible/unclear jobs."""
    if __package__:
        from .check_letter import load_template_spec
        from .common.models import InvalidModelRequestError, UpstreamUnavailableError
        from .critic_letter import critique_and_repair
        from .draft_letter import draft_cover_letter
        from .eligibility import _resolve_optional_float_cap
        from .export_bundle import export_application_bundle
        from .score_jobs import load_confirmed_facts
    else:
        from check_letter import load_template_spec
        from common.models import InvalidModelRequestError, UpstreamUnavailableError
        from critic_letter import critique_and_repair
        from draft_letter import draft_cover_letter
        from eligibility import _resolve_optional_float_cap
        from export_bundle import export_application_bundle
        from score_jobs import load_confirmed_facts

    daily_cost_cap = _resolve_optional_float_cap(settings.get("dailyCostCapUsd", 1.50))
    template_spec = load_template_spec(template_md_path)

    conn = connect(db_path=db_path)
    try:
        ensure_jobs_columns(conn)
        ensure_outputs_columns(conn)
        cutoff_day = _freshness_cutoff_day(settings)
        expire_stale_jobs(conn, cutoff_day=cutoff_day)
        _, facts_list = load_confirmed_facts(conn, facts_path=facts_path)
        facts_by_id = {str(f["id"]): dict(f) for f in facts_list}
        _cfg_tiers, allow_unclear = _resolve_stage6_policy(settings)
        candidates = _load_stage6_candidates(
            conn,
            source_filter=board_filter,
            cutoff_day=cutoff_day,
            tiers=tiers or _cfg_tiers,
            allow_unclear=allow_unclear,
        )

        exported_bundles: list[dict[str, Any]] = []
        blocked_jobs: list[dict[str, Any]] = []
        failed_jobs: list[dict[str, Any]] = []
        stopped_reason: str | None = None
        upstream_unavailable = False
        active_checkpointer = backup_checkpointer or (
            _StageBackupCheckpointer(db_path=db_path, backup_path=stage_backup_path)
            if stage_backup_path is not None
            else None
        )
        attempted = 0

        for job_row in candidates:
            if max_jobs is not None and attempted >= max_jobs:
                stopped_reason = f"max_jobs reached ({max_jobs})"
                break

            today = utc_now_iso()[:10]
            spend_row = conn.execute(
                "SELECT spend_usd FROM daily_spend WHERE utc_date = ?", (today,)
            ).fetchone()
            used_spend = float(spend_row["spend_usd"]) if spend_row else 0.0
            if daily_cost_cap is not None and used_spend >= daily_cost_cap:
                stopped_reason = f"dailyCostCapUsd reached ({used_spend:.4f} >= {daily_cost_cap:.2f})"
                break

            attempted += 1
            job_id = int(job_row["id"])
            verdict = str(job_row["verdict"])

            try:
                eli_meta = json.loads(str(job_row.get("requirements_json") or "{}"))
            except json.JSONDecodeError:
                eli_meta = {}
            eli_reqs = eli_meta.get("requirements") if isinstance(eli_meta, dict) else []
            eli_same_family = bool(
                eli_meta.get("same_family_degraded") if isinstance(eli_meta, dict) else False
            )

            try:
                draft_res = draft_cover_letter(
                    conn,
                    job_row,
                    router=router,
                    settings=settings,
                    confirmed_facts=facts_list,
                    facts_by_id=facts_by_id,
                    template_spec=template_spec,
                    eligibility_requirements=eli_reqs if isinstance(eli_reqs, list) else [],
                    facts_path=facts_path,
                    template_md_path=template_md_path,
                    rules_md_path=rules_md_path,
                    settings_path=settings_path,
                    models_path=models_path,
                    persist=True,
                    backup_path=None,
                )

                critique_wf = critique_and_repair(
                    conn,
                    job_row,
                    draft_res,
                    router=router,
                    settings=settings,
                    confirmed_facts=facts_list,
                    facts_by_id=facts_by_id,
                    template_spec=template_spec,
                    eligibility_requirements=eli_reqs if isinstance(eli_reqs, list) else [],
                    facts_path=facts_path,
                    template_md_path=template_md_path,
                    rules_md_path=rules_md_path,
                    settings_path=settings_path,
                    models_path=models_path,
                    persist=True,
                    backup_path=None,
                )
            except InvalidModelRequestError as exc:
                logger.warning(
                    "Stage 6 skipped job_id=%s (%s) due to invalid model request: %s",
                    job_id,
                    job_row.get("title"),
                    exc,
                )
                failed_jobs.append(
                    {
                        "job_id": job_id,
                        "title": str(job_row.get("title") or ""),
                        "company": str(job_row.get("company") or ""),
                        "verdict": verdict,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )
                gc.collect()
                continue
            except UpstreamUnavailableError as exc:
                logger.warning(
                    "Stage 6 pausing at job_id=%s (%s) after upstream congestion exhausted: %s",
                    job_id,
                    job_row.get("title"),
                    exc,
                )
                stopped_reason = f"upstream_unavailable: {exc}"
                upstream_unavailable = True
                break

            same_family_degraded = bool(
                eli_same_family
                or draft_res.same_family_degraded
                or critique_wf.same_family_degraded
                or critique_wf.audit.same_family_degraded
            )
            audit_approval_required = bool(
                effective_mode == "approval"
                or same_family_degraded
                or verdict == "UNCLEAR"
                or critique_wf.approval_required
                or not critique_wf.passed
            )
            pause_for_gmail = _resolve_pause_for_gmail(effective_mode, settings)
            bundle_approval_required = audit_approval_required if pause_for_gmail else False

            # Synchronize truthful audit approval/family flags prior to bundle audit artifacts.
            critique_wf.same_family_degraded = same_family_degraded
            critique_wf.approval_required = audit_approval_required
            critique_wf.audit.same_family_degraded = same_family_degraded
            critique_wf.audit.approval_required = audit_approval_required
            critique_wf.draft.same_family_degraded = same_family_degraded
            critique_wf.draft.approval_required = audit_approval_required

            export_res = export_application_bundle(
                conn,
                job_row,
                critique_wf.draft,
                critique_workflow=critique_wf,
                facts_by_id=facts_by_id,
                facts_path=facts_path,
                template_md_path=template_md_path,
                template_docx_path=template_docx_path,
                out_dir=out_dir,
                backup_path=None,
                settings=settings,
            )

            if export_res.exported and export_res.bundle_dir is not None:
                output_status = "pending_approval" if bundle_approval_required else "auto_ready"
                _set_output_status(conn, job_id, output_status)
                location_label, employment_label = _format_job_labels(job_row, settings=settings)
                exported_bundles.append(
                    {
                        "job_id": job_id,
                        "title": str(job_row["title"]),
                        "company": str(job_row["company"]),
                        "location": location_label,
                        "employment_type": employment_label,
                        "tier": str(job_row.get("tier") or ""),
                        "verdict": verdict,
                        "approval_required": bundle_approval_required,
                        "review_recommended": audit_approval_required,
                        "same_family_degraded": same_family_degraded,
                        "status": output_status,
                        "bundle_dir": str(export_res.bundle_dir),
                        "docx_path": str(export_res.docx_path),
                        "gaps_summary": _format_gaps_summary(verdict, critique_wf.draft.gaps),
                        "apply_url": str(job_row["apply_url"]),
                    }
                )
            else:
                _set_output_status(conn, job_id, "blocked")
                blocked_jobs.append(
                    {
                        "job_id": job_id,
                        "title": str(job_row["title"]),
                        "company": str(job_row["company"]),
                        "verdict": verdict,
                        "reasons": list(export_res.block_reasons),
                    }
                )
            if active_checkpointer is not None:
                active_checkpointer.maybe_checkpoint(conn=conn)
            gc.collect()

        return {
            "candidate_count": len(candidates),
            "attempted_count": attempted,
            "exported_count": len(exported_bundles),
            "blocked_count": len(blocked_jobs),
            "failed_count": len(failed_jobs),
            "stopped_reason": stopped_reason,
            "upstream_unavailable": upstream_unavailable,
            "exported_bundles": exported_bundles,
            "blocked_jobs": blocked_jobs,
            "failed_jobs": failed_jobs,
        }
    finally:
        conn.close()


class _PipelineInterrupted(BaseException):
    """Raised by SIGTERM/SIGINT handlers so active run records close cleanly."""


def _install_parent_death_signal(parent_pid: int | None) -> None:
    """Ask Linux kernel to send SIGTERM if the spawning parent process dies."""
    if parent_pid is None:
        return
    if sys.platform.startswith("linux"):
        try:
            libc = ctypes.CDLL(None)
            prctl = getattr(libc, "prctl", None)
            if prctl is not None:
                prctl(1, int(signal.SIGTERM), 0, 0, 0)  # PR_SET_PDEATHSIG = 1
        except Exception:
            logger.debug("Unable to set PR_SET_PDEATHSIG", exc_info=True)
    if os.getppid() != int(parent_pid):
        raise _PipelineInterrupted(
            f"Parent process {parent_pid} exited before pipeline startup (ppid={os.getppid()})"
        )


@contextmanager
def _pipeline_lock(db_path: Path, *, wait_seconds: float = 0.0) -> Iterator[None]:
    """Acquire non-blocking single-flight advisory lock alongside the SQLite ledger."""
    if fcntl is None:
        yield
        return
    lock_path = db_path.with_suffix(".pipeline.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    locked = False
    deadline = time.monotonic() + max(0.0, float(wait_seconds))
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
                break
            except BlockingIOError as exc:
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        f"Another run_pipeline.py instance is already active for {db_path}"
                    ) from exc
                time.sleep(0.25)
        os.ftruncate(fd, 0)
        os.write(fd, f"{os.getpid()}\n".encode("ascii"))
        yield
    finally:
        try:
            if locked:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _recover_stale_runs(
    db_path: Path,
    backup_path: Path | None,
    *,
    preserve_run_id: int | None = None,
) -> int:
    """Close any orphaned runs rows whose previous process terminated uncleanly."""
    if not db_path.exists():
        return 0
    conn = connect(db_path=db_path)
    try:
        init_schema(conn)
        if preserve_run_id is not None:
            stale_rows = conn.execute(
                "SELECT id FROM runs WHERE ended_at IS NULL AND id != ? ORDER BY id ASC",
                (int(preserve_run_id),),
            ).fetchall()
        else:
            stale_rows = conn.execute(
                "SELECT id FROM runs WHERE ended_at IS NULL ORDER BY id ASC"
            ).fetchall()
        if not stale_rows:
            return 0
        ended_at = utc_now_iso()
        with conn:
            if preserve_run_id is not None:
                conn.execute(
                    """
                    UPDATE runs
                       SET ended_at = ?,
                           error = COALESCE(
                               error,
                               'Interrupted or timed out externally before clean completion (recovered on next run)'
                           )
                     WHERE ended_at IS NULL AND id != ?
                    """,
                    (ended_at, int(preserve_run_id)),
                )
            else:
                conn.execute(
                    """
                    UPDATE runs
                       SET ended_at = ?,
                           error = COALESCE(
                               error,
                               'Interrupted or timed out externally before clean completion (recovered on next run)'
                           )
                     WHERE ended_at IS NULL
                    """,
                    (ended_at,),
                )
        if backup_path is not None:
            backup_ledger(conn, backup_path=backup_path)
        logger.warning(
            "Recovered %d stale unclosed run(s) in %s: %s",
            len(stale_rows),
            db_path,
            [int(r["id"]) for r in stale_rows],
        )
        return len(stale_rows)
    finally:
        conn.close()


def _resolve_effective_max_jobs(
    explicit_max_jobs: int | None,
    settings: dict[str, Any],
) -> int | None:
    """Resolve max_jobs CLI override or config maxJobsPerRun default (<=0 means uncapped)."""
    if explicit_max_jobs is not None:
        return None if int(explicit_max_jobs) <= 0 else int(explicit_max_jobs)
    cfg_max = settings.get("maxJobsPerRun")
    if cfg_max is not None and int(cfg_max) > 0:
        return int(cfg_max)
    return None


def _resolve_pause_for_gmail(
    effective_mode: str,
    settings: dict[str, Any],
    *,
    explicit_pause: bool | None = None,
) -> bool:
    """Resolve whether n8n should pause on Gmail approval nodes for review-flagged bundles."""
    if explicit_pause is not None:
        return bool(explicit_pause)
    if effective_mode == "approval":
        return True
    approval_cfg = settings.get("approval")
    if isinstance(approval_cfg, dict) and "pauseForGmail" in approval_cfg:
        return bool(approval_cfg.get("pauseForGmail", True))
    return True


def _load_runtime_deps() -> dict[str, Any]:
    """Lazy-load runtime pipeline stage functions cleanly for both package and script modes."""
    if __package__:
        from .common.models import (
            ModelRouter as RuntimeModelRouter,
            UpstreamUnavailableError,
        )
        from .decision_gate import run_decision_gate_batch
        from .eligibility import run_eligibility_batch
        from .ingest_jobs import run_ingest_cycle
        from .rerank_jobs import rerank_candidates
        from .score_jobs import load_confirmed_facts, load_settings, score_candidates
    else:
        from common.models import (
            ModelRouter as RuntimeModelRouter,
            UpstreamUnavailableError,
        )
        from decision_gate import run_decision_gate_batch
        from eligibility import run_eligibility_batch
        from ingest_jobs import run_ingest_cycle
        from rerank_jobs import rerank_candidates
        from score_jobs import load_confirmed_facts, load_settings, score_candidates

    return {
        "ModelRouter": RuntimeModelRouter,
        "UpstreamUnavailableError": UpstreamUnavailableError,
        "run_decision_gate_batch": run_decision_gate_batch,
        "run_eligibility_batch": run_eligibility_batch,
        "run_ingest_cycle": run_ingest_cycle,
        "rerank_candidates": rerank_candidates,
        "load_confirmed_facts": load_confirmed_facts,
        "load_settings": load_settings,
        "score_candidates": score_candidates,
    }


def _resolve_runtime_settings(
    *,
    mode: str | None,
    pause_for_gmail: bool | None,
    boards: Sequence[str] | None,
    max_jobs: int | None,
    settings_path: Path,
    deps: dict[str, Any],
) -> tuple[str, bool, set[str] | None, dict[str, Any], int | None]:
    """Load settings and resolve effective mode, Gmail pause policy, board filter, and cap."""
    settings = deps["load_settings"](settings_path)
    effective_mode = (mode or str(settings.get("mode", "approval"))).strip().lower()
    if effective_mode not in VALID_MODES:
        raise ValueError(f"Unsupported mode {effective_mode!r}; expected one of {sorted(VALID_MODES)}")

    pause_gmail = _resolve_pause_for_gmail(
        effective_mode, settings, explicit_pause=pause_for_gmail
    )
    board_filter = {b.strip() for b in boards if b and b.strip()} if boards else None
    effective_settings = dict(settings)
    effective_settings["mode"] = effective_mode
    approval_cfg = (
        dict(effective_settings.get("approval") or {})
        if isinstance(effective_settings.get("approval"), dict)
        else {}
    )
    approval_cfg["pauseForGmail"] = pause_gmail
    effective_settings["approval"] = approval_cfg
    resolved_max_jobs = _resolve_effective_max_jobs(max_jobs, effective_settings)
    return effective_mode, pause_gmail, board_filter, effective_settings, resolved_max_jobs


def _collect_pending_approvals_for_mode(
    *,
    db_path: Path,
    effective_mode: str,
    effective_settings: dict[str, Any],
    board_filter: set[str] | None,
) -> list[dict[str, Any]]:
    """Return non-stale pending_approval bundles when operating in approval mode."""
    if effective_mode != "approval":
        return []
    cutoff_day = _freshness_cutoff_day(effective_settings)
    pending_conn = connect(db_path=db_path)
    try:
        ensure_jobs_columns(pending_conn)
        ensure_outputs_columns(pending_conn)
        expire_stale_jobs(pending_conn, cutoff_day=cutoff_day)
        return _load_pending_approval_bundles(
            pending_conn,
            source_filter=board_filter,
            cutoff_day=cutoff_day,
        )
    finally:
        pending_conn.close()


def _execute_stage0_step(
    *,
    deps: dict[str, Any],
    db_path: Path,
    settings_path: Path,
    effective_settings: dict[str, Any],
    effective_mode: str,
    max_details_per_board: int,
    board_filter: set[str] | None,
    force_ingest: bool,
    backup_checkpointer: _StageBackupCheckpointer,
) -> tuple[dict[str, Any], list[dict[str, Any]], bool]:
    """Execute Stage 0 ingestion and determine whether pending-approval fast-resume applies."""
    freshness_cfg = effective_settings.get("freshness") or {}
    ingest_cooldown = (
        0.0
        if (force_ingest or board_filter is not None)
        else max(0.0, float(freshness_cfg.get("ingestCooldownMinutes", 180)))
    )
    stage0 = deps["run_ingest_cycle"](
        db_path=db_path,
        backup_path=None,
        settings_path=settings_path,
        max_details_per_board=max_details_per_board,
        board_filter=board_filter,
        cooldown_minutes=ingest_cooldown,
        force_ingest=force_ingest,
    )
    stats0 = stage0.get("stats") or {}
    boards0 = stage0.get("boards") or []
    stage0_summary = {
        "boards_processed": len(boards0),
        "boards_executed": int(stage0.get("boards_executed", 0)),
        "boards_skipped_cooldown": int(stage0.get("boards_skipped_cooldown", 0)),
        "boards": boards0,
        "discovery": stage0.get("discovery") or {},
        "processed": int(stats0.get("processed", 0)),
        "inserted_or_updated": int(stats0.get("inserted_or_updated", 0)),
        "dedup_merged": int(stats0.get("dedup_merged", 0)),
        "stale_posted_rejected": int(stats0.get("stale_posted_rejected", 0)),
        "expired_or_closed": int(stats0.get("expired_or_closed", 0)),
        "prefilter_passed": int(stats0.get("prefilter_passed", 0)),
        "prefilter_excluded": int(stats0.get("prefilter_excluded", 0)),
    }
    if int(stage0.get("boards_executed", 0)) > 0:
        backup_checkpointer.maybe_checkpoint(force=True)
    gc.collect()

    pending_bundles = _collect_pending_approvals_for_mode(
        db_path=db_path,
        effective_mode=effective_mode,
        effective_settings=effective_settings,
        board_filter=board_filter,
    )
    fast_resume = bool(
        effective_mode == "approval"
        and pending_bundles
        and not force_ingest
        and board_filter is None
        and int(stage0.get("boards_executed", 0)) == 0
    )
    return stage0_summary, pending_bundles, fast_resume


def _execute_decision_gate_step(
    *,
    deps: dict[str, Any],
    db_path: Path,
    settings_path: Path,
    effective_settings: dict[str, Any],
    backup_checkpointer: _StageBackupCheckpointer,
) -> dict[str, Any]:
    """Run Stage 1 gemini-decision-1 screening gate before vector scoring and reranking."""
    dg_cfg = effective_settings.get("decisionGate") or {}
    if not isinstance(dg_cfg, dict) or not bool(dg_cfg.get("enabled", False)):
        return {"enabled": False, "skipped_reason": "decision_gate_disabled"}
    summary = deps["run_decision_gate_batch"](
        db_path=db_path,
        backup_path=None,
        settings_path=settings_path,
        settings=effective_settings,
    )
    if summary.get("stopped_reason") == "auth_error":
        sample = "; ".join(summary.get("sample_errors") or [])
        raise RuntimeError(
            f"Stage 1 gemini-decision-1 auth failed (zero fallback): {sample}"
        )
    backup_checkpointer.maybe_checkpoint()
    gc.collect()
    return summary


def _execute_stage1_2_step(
    *,
    deps: dict[str, Any],
    db_path: Path,
    settings_path: Path,
    facts_path: Path,
    effective_settings: dict[str, Any],
    backup_checkpointer: _StageBackupCheckpointer,
) -> tuple[int, dict[str, Any], list[int], list[dict[str, Any]]]:
    """Snapshot missing rerank IDs, run Stage 1-2 scoring, and return concise candidate previews."""
    facts_ver, _, needing_rerank_ids = _snapshot_needing_rerank_ids(
        db_path, settings=effective_settings, facts_path=facts_path
    )
    stage1_2 = deps["score_candidates"](
        db_path=db_path,
        backup_path=None,
        settings_path=settings_path,
        facts_path=facts_path,
        persist_tiers=True,
    )
    selected_rows = stage1_2.get("selected") or []
    selected_ids = [int(item["job_id"]) for item in selected_rows]
    rerank_ids = [jid for jid in selected_ids if jid in needing_rerank_ids]
    top_candidates = [
        {
            "job_id": int(item["job_id"]),
            "company": str(item.get("company") or ""),
            "title": str(item.get("title") or ""),
            "tier": str(item.get("tier") or ""),
            "score": round(float(item.get("composite_score") or 0.0), 4),
            "location_mode": str(item.get("location_mode") or ""),
        }
        for item in selected_rows[:25]
    ]
    stage1_2_summary = {
        "candidate_jobs": int(stage1_2.get("candidate_jobs", 0)),
        "total_passages": int(stage1_2.get("total_passages", 0)),
        "stage1_triggered": bool(stage1_2.get("stage1_triggered")),
        "selected_count": int(stage1_2.get("selected_count", 0)),
        "overflow_count": int(stage1_2.get("overflow_count", 0)),
    }
    del stage1_2, selected_rows
    backup_checkpointer.maybe_checkpoint()
    gc.collect()
    return facts_ver, stage1_2_summary, rerank_ids, top_candidates


def _execute_stage3_4_step(
    *,
    deps: dict[str, Any],
    db_path: Path,
    settings_path: Path,
    facts_path: Path,
    models_path: Path,
    rerank_ids: Sequence[int],
    backup_checkpointer: _StageBackupCheckpointer,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run Stage 3-4 NVIDIA reranking on needing_rerank candidates and summarize tiers."""
    if not rerank_ids:
        return (
            {
                "requested_jobs": 0,
                "candidate_jobs": 0,
                "reranked_count": 0,
                "failed_count": 0,
                "tier_counts": {},
                "skipped_reason": "all_selected_candidates_fresh_and_ranked",
            },
            [],
        )
    stage3_4 = deps["rerank_candidates"](
        db_path=db_path,
        backup_path=None,
        settings_path=settings_path,
        facts_path=facts_path,
        models_path=models_path,
        job_ids=list(rerank_ids),
        persist=True,
    )
    rerank_results = stage3_4.get("results") or []
    tier_counts: dict[str, int] = {}
    for item in rerank_results:
        tier_key = str(item.get("tier") or "")
        tier_counts[tier_key] = tier_counts.get(tier_key, 0) + 1
    reranked_preview = [
        {
            "job_id": int(item["job_id"]),
            "company": str(item.get("company") or ""),
            "title": str(item.get("title") or ""),
            "tier": str(item.get("tier") or ""),
            "score": round(float(item.get("composite_score") or 0.0), 4),
        }
        for item in rerank_results[:25]
    ]
    stage3_4_summary = {
        "requested_jobs": len(rerank_ids),
        "candidate_jobs": int(stage3_4.get("candidate_jobs", 0)),
        "reranked_count": int(stage3_4.get("reranked_count", 0)),
        "failed_count": int(stage3_4.get("failed_count", 0)),
        "tier_counts": tier_counts,
        "failed_jobs": stage3_4.get("failed_jobs") or [],
    }
    backup_checkpointer.maybe_checkpoint()
    gc.collect()
    return stage3_4_summary, reranked_preview


def _build_stage5_summary(
    *,
    processed: int,
    skipped: int,
    failed_jobs: list[dict[str, Any]],
    stopped_reasons: list[str],
    results: Sequence[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, int], list[dict[str, Any]]]:
    """Assemble Stage 5 summary, verdict counts, and human-inspectable decision previews."""
    verdict_counts: dict[str, int] = {"ELIGIBLE": 0, "INELIGIBLE": 0, "UNCLEAR": 0}
    decisions_preview: list[dict[str, Any]] = []
    for item in results:
        v = str(item.get("verdict") or "").upper()
        if v in verdict_counts:
            verdict_counts[v] += 1
        elif v:
            verdict_counts[v] = verdict_counts.get(v, 0) + 1
        if len(decisions_preview) < 40:
            decisions_preview.append(
                {
                    "job_id": item.get("job_id"),
                    "company": str(item.get("company") or ""),
                    "title": str(item.get("title") or ""),
                    "tier": str(item.get("tier") or ""),
                    "verdict": v,
                    "reason": str(item.get("reason") or ""),
                }
            )
    summary = {
        "processed_count": processed,
        "failed_count": len(failed_jobs),
        "skipped_cached": skipped,
        "verdict_counts": verdict_counts,
        "stopped_reason": "; ".join(stopped_reasons) if stopped_reasons else None,
        "failed_jobs": failed_jobs,
    }
    return summary, verdict_counts, decisions_preview


def run_pipeline(
    *,
    mode: str | None = None,
    pause_for_gmail: bool | None = None,
    boards: Sequence[str] | None = None,
    max_jobs: int | None = None,
    max_details_per_board: int = 10,
    db_path: Path = DEFAULT_DB_PATH,
    backup_path: Path | None = DEFAULT_BACKUP_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
    settings_path: Path = DEFAULT_SETTINGS_PATH,
    facts_path: Path = DEFAULT_FACTS_JSON,
    models_path: Path = DEFAULT_MODELS_PATH,
    template_md_path: Path = DEFAULT_TEMPLATE_MD,
    template_docx_path: Path = DEFAULT_TEMPLATE_DOCX,
    rules_md_path: Path = DEFAULT_RULES_MD,
    dry_run: bool = False,
    parent_pid: int | None = None,
    lock_wait_seconds: float = 0.0,
    force_ingest: bool = False,
    router: ModelRouter | None = None,
) -> dict[str, Any]:
    """Run Stage 0->6+Gates+Export with per-board checkpoints and pending-approval fast resume."""
    deps = _load_runtime_deps()
    RuntimeModelRouter = deps["ModelRouter"]
    UpstreamUnavailableError = deps["UpstreamUnavailableError"]

    effective_mode, pause_gmail, board_filter, effective_settings, resolved_max_jobs = (
        _resolve_runtime_settings(
            mode=mode,
            pause_for_gmail=pause_for_gmail,
            boards=boards,
            max_jobs=max_jobs,
            settings_path=settings_path,
            deps=deps,
        )
    )

    if dry_run:
        return _dry_run_summary(
            effective_mode=effective_mode,
            board_filter=board_filter,
            max_jobs=resolved_max_jobs,
            db_path=db_path,
            settings=effective_settings,
            facts_path=facts_path,
        )

    _install_parent_death_signal(parent_pid)
    _wait_for_active_stage_run(db_path, wait_seconds=lock_wait_seconds)
    with _pipeline_lock(db_path, wait_seconds=lock_wait_seconds):
        _recover_stale_runs(db_path, backup_path)
        run_id, started_at = _open_run_record(db_path=db_path, mode=effective_mode)
        stages_summary: dict[str, Any] = {}
        backup_checkpointer = _StageBackupCheckpointer(db_path=db_path, backup_path=backup_path)

        prev_sigterm = signal.getsignal(signal.SIGTERM)
        prev_sigint = signal.getsignal(signal.SIGINT)

        def _on_signal(signum: int, _frame: Any) -> None:
            sig_name = signal.Signals(signum).name
            raise _PipelineInterrupted(f"Received signal {sig_name} ({signum})")

        signal.signal(signal.SIGTERM, _on_signal)
        signal.signal(signal.SIGINT, _on_signal)

        try:
            stage0_summary, pending_bundles, fast_resume = _execute_stage0_step(
                deps=deps,
                db_path=db_path,
                settings_path=settings_path,
                effective_settings=effective_settings,
                effective_mode=effective_mode,
                max_details_per_board=max_details_per_board,
                board_filter=board_filter,
                force_ingest=force_ingest,
                backup_checkpointer=backup_checkpointer,
            )
            stages_summary["stage0_ingest"] = stage0_summary

            if fast_resume:
                facts_conn = connect(db_path=db_path)
                try:
                    facts_ver, _ = deps["load_confirmed_facts"](facts_conn, facts_path=facts_path)
                finally:
                    facts_conn.close()
                stages_summary["stage1_2_score"] = {"skipped_reason": "fast_resume_pending_approvals"}
                stages_summary["stage3_4_rerank"] = {"skipped_reason": "fast_resume_pending_approvals"}
                stages_summary["stage5_eligibility"] = {"skipped_reason": "fast_resume_pending_approvals"}
                stages_summary["stage6_export"] = {
                    "resumed_pending_count": len(pending_bundles),
                    "exported_count": len(pending_bundles),
                    "stopped_reason": "fast_resume_pending_approvals",
                }
                ended_at = _close_run_record(
                    db_path=db_path,
                    backup_path=backup_path,
                    run_id=run_id,
                    result_payload={
                        "facts_version": facts_ver,
                        "resumed_pending_only": True,
                        **stages_summary,
                    },
                    error_text=None,
                )
                return {
                    "ok": True,
                    "dry_run": False,
                    "resumed_pending_only": True,
                    "pending_resumed_count": len(pending_bundles),
                    "run_id": run_id,
                    "started_at": started_at,
                    "ended_at": ended_at,
                    "mode": effective_mode,
                    "pause_for_gmail": pause_gmail,
                    "facts_version": facts_ver,
                    "max_jobs": resolved_max_jobs,
                    "approval_email_configured": bool(get_secret("APPROVAL_EMAIL")),
                    "stages": stages_summary,
                    "exported_bundles": pending_bundles,
                    "blocked_jobs": [],
                }

            stages_summary["stage1_decision_gate"] = _execute_decision_gate_step(
                deps=deps,
                db_path=db_path,
                settings_path=settings_path,
                effective_settings=effective_settings,
                backup_checkpointer=backup_checkpointer,
            )

            facts_ver, stage1_2_summary, rerank_ids, _ = _execute_stage1_2_step(
                deps=deps,
                db_path=db_path,
                settings_path=settings_path,
                facts_path=facts_path,
                effective_settings=effective_settings,
                backup_checkpointer=backup_checkpointer,
            )
            stages_summary["stage1_2_score"] = stage1_2_summary

            stage3_4_summary, _ = _execute_stage3_4_step(
                deps=deps,
                db_path=db_path,
                settings_path=settings_path,
                facts_path=facts_path,
                models_path=models_path,
                rerank_ids=rerank_ids,
                backup_checkpointer=backup_checkpointer,
            )
            stages_summary["stage3_4_rerank"] = stage3_4_summary

            # Stage 5 + Stage 6 + Gates 1/2 + Atomic Export in configured priority Tier waves (e.g. A -> B).
            active_router = router or RuntimeModelRouter(models_path=models_path)
            stage6_tiers, _allow_unclear = _resolve_stage6_policy(effective_settings)
            tier_waves: tuple[tuple[str, ...], ...] = tuple((t,) for t in stage6_tiers)
            s5_processed = 0
            s5_results: list[dict[str, Any]] = []
            s5_failed_jobs: list[dict[str, Any]] = []
            s5_skipped = 0
            s5_stopped_reasons: list[str] = []
            s6_candidates_total = 0
            s6_attempted_total = 0
            s6_exported_bundles: list[dict[str, Any]] = []
            s6_blocked_jobs: list[dict[str, Any]] = []
            s6_failed_jobs: list[dict[str, Any]] = []
            s6_stopped_reason: str | None = None
            upstream_unavailable_error: str | None = None

            for wave_tiers in tier_waves:
                stage5 = deps["run_eligibility_batch"](
                    db_path=db_path,
                    backup_path=None,
                    facts_path=facts_path,
                    settings_path=settings_path,
                    models_path=models_path,
                    tiers=wave_tiers,
                    router=active_router,
                )
                s5_processed += int(stage5.get("processed_count") or 0)
                s5_skipped += int(stage5.get("skipped_cached") or 0)
                s5_results.extend(stage5.get("results") or [])
                s5_failed_jobs.extend(stage5.get("failed_jobs") or [])
                if stage5.get("stopped_reason"):
                    s5_stopped_reasons.append(
                        f"Tier {','.join(wave_tiers)}: {stage5['stopped_reason']}"
                    )
                if stage5.get("upstream_unavailable"):
                    upstream_unavailable_error = str(
                        stage5.get("stopped_reason") or "Stage 5 upstream unavailable"
                    )

                remaining_max_jobs = (
                    None
                    if resolved_max_jobs is None
                    else max(0, int(resolved_max_jobs) - s6_attempted_total)
                )
                if remaining_max_jobs is not None and remaining_max_jobs <= 0:
                    s6_stopped_reason = f"max_jobs reached ({resolved_max_jobs})"
                    break

                stage6 = _execute_stage6_and_export(
                    db_path=db_path,
                    out_dir=out_dir,
                    stage_backup_path=None,
                    backup_checkpointer=backup_checkpointer,
                    settings=effective_settings,
                    effective_mode=effective_mode,
                    facts_path=facts_path,
                    models_path=models_path,
                    template_md_path=template_md_path,
                    template_docx_path=template_docx_path,
                    rules_md_path=rules_md_path,
                    settings_path=settings_path,
                    max_jobs=remaining_max_jobs,
                    board_filter=board_filter,
                    tiers=wave_tiers,
                    router=active_router,
                )
                s6_candidates_total += int(stage6["candidate_count"])
                s6_attempted_total += int(stage6["attempted_count"])
                s6_exported_bundles.extend(stage6["exported_bundles"] or [])
                s6_blocked_jobs.extend(stage6["blocked_jobs"] or [])
                s6_failed_jobs.extend(stage6.get("failed_jobs") or [])
                if stage6.get("upstream_unavailable"):
                    upstream_unavailable_error = str(
                        stage6.get("stopped_reason") or "Stage 6 upstream unavailable"
                    )
                if resolved_max_jobs is not None and s6_attempted_total >= resolved_max_jobs:
                    s6_stopped_reason = f"max_jobs reached ({resolved_max_jobs})"
                    break
                if stage6.get("stopped_reason"):
                    s6_stopped_reason = str(stage6["stopped_reason"])
                    if "dailyCostCapUsd" in s6_stopped_reason:
                        break
                if upstream_unavailable_error:
                    break

            s5_summary, _, _ = _build_stage5_summary(
                processed=s5_processed,
                skipped=s5_skipped,
                failed_jobs=s5_failed_jobs,
                stopped_reasons=s5_stopped_reasons,
                results=s5_results,
            )
            stages_summary["stage5_eligibility"] = s5_summary
            seen_bundle_ids = {int(b["job_id"]) for b in pending_bundles}
            merged_bundles = list(pending_bundles) + [
                b for b in s6_exported_bundles if int(b["job_id"]) not in seen_bundle_ids
            ]
            stages_summary["stage6_export"] = {
                "candidate_count": s6_candidates_total,
                "attempted_count": s6_attempted_total,
                "exported_count": len(s6_exported_bundles),
                "pending_resumed_count": len(pending_bundles),
                "blocked_count": len(s6_blocked_jobs),
                "failed_count": len(s6_failed_jobs),
                "stopped_reason": s6_stopped_reason,
                "failed_jobs": s6_failed_jobs,
            }
            partial_upstream_outage = bool(upstream_unavailable_error)
            if partial_upstream_outage and len(merged_bundles) == 0:
                raise UpstreamUnavailableError(upstream_unavailable_error)

            ended_at = _close_run_record(
                db_path=db_path,
                backup_path=backup_path,
                run_id=run_id,
                result_payload={
                    "facts_version": facts_ver,
                    "partial_upstream_outage": partial_upstream_outage,
                    **stages_summary,
                },
                error_text=None,
            )

            return {
                "ok": True,
                "dry_run": False,
                "resumed_pending_only": False,
                "partial_upstream_outage": partial_upstream_outage,
                "upstream_warning": upstream_unavailable_error,
                "pending_resumed_count": len(pending_bundles),
                "run_id": run_id,
                "started_at": started_at,
                "ended_at": ended_at,
                "mode": effective_mode,
                "pause_for_gmail": pause_gmail,
                "facts_version": facts_ver,
                "max_jobs": resolved_max_jobs,
                "approval_email_configured": bool(get_secret("APPROVAL_EMAIL")),
                "stages": stages_summary,
                "exported_bundles": merged_bundles,
                "blocked_jobs": s6_blocked_jobs,
                "failed_jobs": [*s5_failed_jobs, *s6_failed_jobs],
            }
        except BaseException as exc:
            if isinstance(exc, _PipelineInterrupted):
                logger.warning("Pipeline run %s interrupted: %s", run_id, exc)
            else:
                logger.exception("Pipeline run %s failed: %s", run_id, exc)
            try:
                signal.signal(signal.SIGTERM, prev_sigterm)
                signal.signal(signal.SIGINT, prev_sigint)
                _close_run_record(
                    db_path=db_path,
                    backup_path=backup_path,
                    run_id=run_id,
                    result_payload=stages_summary or None,
                    error_text=f"{type(exc).__name__}: {exc}",
                )
            except Exception:
                logger.exception("Failed to record error status onto run_id=%s", run_id)
            raise
        finally:
            signal.signal(signal.SIGTERM, prev_sigterm)
            signal.signal(signal.SIGINT, prev_sigint)


def run_pipeline_stage(
    *,
    stage: str,
    run_id: int | None = None,
    mode: str | None = None,
    pause_for_gmail: bool | None = None,
    boards: Sequence[str] | None = None,
    max_jobs: int | None = None,
    max_details_per_board: int = 10,
    db_path: Path = DEFAULT_DB_PATH,
    backup_path: Path | None = DEFAULT_BACKUP_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
    settings_path: Path = DEFAULT_SETTINGS_PATH,
    facts_path: Path = DEFAULT_FACTS_JSON,
    models_path: Path = DEFAULT_MODELS_PATH,
    template_md_path: Path = DEFAULT_TEMPLATE_MD,
    template_docx_path: Path = DEFAULT_TEMPLATE_DOCX,
    rules_md_path: Path = DEFAULT_RULES_MD,
    parent_pid: int | None = None,
    lock_wait_seconds: float = 0.0,
    force_ingest: bool = False,
    router: ModelRouter | None = None,
) -> dict[str, Any]:
    """Execute one named pipeline stage for multi-node n8n orchestration using a shared run_id."""
    norm_stage = stage.strip().lower()
    if norm_stage not in VALID_STAGES:
        raise ValueError(f"Unsupported stage {stage!r}; expected one of {VALID_STAGES}")
    if norm_stage != "ingest" and run_id is None:
        raise ValueError(f"--stage {norm_stage!r} requires --run-id from --stage ingest")

    deps = _load_runtime_deps()
    RuntimeModelRouter = deps["ModelRouter"]
    UpstreamUnavailableError = deps["UpstreamUnavailableError"]

    effective_mode, pause_gmail, board_filter, effective_settings, resolved_max_jobs = (
        _resolve_runtime_settings(
            mode=mode,
            pause_for_gmail=pause_for_gmail,
            boards=boards,
            max_jobs=max_jobs,
            settings_path=settings_path,
            deps=deps,
        )
    )

    _install_parent_death_signal(parent_pid)
    if norm_stage == "ingest":
        _wait_for_active_stage_run(db_path, wait_seconds=lock_wait_seconds)

    with _pipeline_lock(db_path, wait_seconds=lock_wait_seconds):
        if norm_stage == "ingest":
            _recover_stale_runs(db_path, backup_path)
            active_run_id, started_at = _open_run_record(db_path=db_path, mode=effective_mode)
            run_state: dict[str, Any] = {
                "started_at": started_at,
                "mode": effective_mode,
                "pause_for_gmail": pause_gmail,
                "max_jobs": resolved_max_jobs,
                "stages": {},
            }
        else:
            active_run_id = int(run_id)  # type: ignore[arg-type]
            run_state = _load_run_state(db_path, active_run_id)
            started_at = str(run_state.get("started_at") or utc_now_iso())

        backup_checkpointer = _StageBackupCheckpointer(db_path=db_path, backup_path=backup_path)
        prev_sigterm = signal.getsignal(signal.SIGTERM)
        prev_sigint = signal.getsignal(signal.SIGINT)

        def _on_signal(signum: int, _frame: Any) -> None:
            sig_name = signal.Signals(signum).name
            raise _PipelineInterrupted(f"Received signal {sig_name} ({signum})")

        signal.signal(signal.SIGTERM, _on_signal)
        signal.signal(signal.SIGINT, _on_signal)
        _write_stage_marker(db_path, run_id=active_run_id, stage=norm_stage, in_flight=True)

        try:
            stages_map: dict[str, Any] = dict(run_state.get("stages") or {})
            fast_resume = bool(run_state.get("fast_resume", False))

            if norm_stage == "ingest":
                stage0_summary, pending_bundles, fast_resume = _execute_stage0_step(
                    deps=deps,
                    db_path=db_path,
                    settings_path=settings_path,
                    effective_settings=effective_settings,
                    effective_mode=effective_mode,
                    max_details_per_board=max_details_per_board,
                    board_filter=board_filter,
                    force_ingest=force_ingest,
                    backup_checkpointer=backup_checkpointer,
                )
                facts_conn = connect(db_path=db_path)
                try:
                    facts_ver, _ = deps["load_confirmed_facts"](facts_conn, facts_path=facts_path)
                finally:
                    facts_conn.close()
                stages_map["stage0_ingest"] = stage0_summary
                run_state["facts_version"] = facts_ver
                run_state["fast_resume"] = fast_resume
                run_state["stages"] = stages_map
                _save_run_state(db_path, active_run_id, run_state)
                _write_stage_marker(
                    db_path, run_id=active_run_id, stage=norm_stage, in_flight=False
                )
                return {
                    "ok": True,
                    "stage": "ingest",
                    "run_id": active_run_id,
                    "started_at": started_at,
                    "mode": effective_mode,
                    "pause_for_gmail": pause_gmail,
                    "fast_resume": fast_resume,
                    "facts_version": facts_ver,
                    "max_jobs": resolved_max_jobs,
                    "pending_approvals_queued": len(pending_bundles),
                    **stage0_summary,
                }

            if norm_stage == "decision":
                if fast_resume:
                    stages_map["stage1_decision_gate"] = {"skipped_reason": "fast_resume_pending_approvals"}
                    run_state["stages"] = stages_map
                    _save_run_state(db_path, active_run_id, run_state)
                    _write_stage_marker(
                        db_path, run_id=active_run_id, stage=norm_stage, in_flight=False
                    )
                    return {
                        "ok": True,
                        "stage": "decision",
                        "run_id": active_run_id,
                        "fast_resume": True,
                        "skipped_reason": "fast_resume_pending_approvals",
                        "evaluated": 0,
                    }
                decision_summary = _execute_decision_gate_step(
                    deps=deps,
                    db_path=db_path,
                    settings_path=settings_path,
                    effective_settings=effective_settings,
                    backup_checkpointer=backup_checkpointer,
                )
                stages_map["stage1_decision_gate"] = decision_summary
                run_state["stages"] = stages_map
                _save_run_state(db_path, active_run_id, run_state)
                _write_stage_marker(
                    db_path, run_id=active_run_id, stage=norm_stage, in_flight=False
                )
                return {
                    "ok": True,
                    "stage": "decision",
                    "run_id": active_run_id,
                    "fast_resume": False,
                    **decision_summary,
                }

            if norm_stage == "score":
                if fast_resume:
                    stages_map["stage1_2_score"] = {"skipped_reason": "fast_resume_pending_approvals"}
                    run_state["_rerank_ids"] = []
                    run_state["stages"] = stages_map
                    _save_run_state(db_path, active_run_id, run_state)
                    _write_stage_marker(
                        db_path, run_id=active_run_id, stage=norm_stage, in_flight=False
                    )
                    return {
                        "ok": True,
                        "stage": "score",
                        "run_id": active_run_id,
                        "fast_resume": True,
                        "skipped_reason": "fast_resume_pending_approvals",
                        "candidate_jobs": 0,
                        "stage1_triggered": False,
                        "selected_count": 0,
                        "needing_rerank_count": 0,
                        "overflow_count": 0,
                        "top_candidates": [],
                    }
                if "stage1_decision_gate" not in stages_map:
                    stages_map["stage1_decision_gate"] = _execute_decision_gate_step(
                        deps=deps,
                        db_path=db_path,
                        settings_path=settings_path,
                        effective_settings=effective_settings,
                        backup_checkpointer=backup_checkpointer,
                    )
                facts_ver, stage1_2_summary, rerank_ids, top_candidates = _execute_stage1_2_step(
                    deps=deps,
                    db_path=db_path,
                    settings_path=settings_path,
                    facts_path=facts_path,
                    effective_settings=effective_settings,
                    backup_checkpointer=backup_checkpointer,
                )
                stages_map["stage1_2_score"] = stage1_2_summary
                run_state["facts_version"] = facts_ver
                run_state["_rerank_ids"] = rerank_ids
                run_state["stages"] = stages_map
                _save_run_state(db_path, active_run_id, run_state)
                _write_stage_marker(
                    db_path, run_id=active_run_id, stage=norm_stage, in_flight=False
                )
                return {
                    "ok": True,
                    "stage": "score",
                    "run_id": active_run_id,
                    "fast_resume": False,
                    **stage1_2_summary,
                    "needing_rerank_count": len(rerank_ids),
                    "top_candidates": top_candidates,
                }

            if norm_stage == "rerank":
                rerank_ids = [int(x) for x in (run_state.pop("_rerank_ids", []) or [])]
                if fast_resume:
                    stages_map["stage3_4_rerank"] = {"skipped_reason": "fast_resume_pending_approvals"}
                    run_state["stages"] = stages_map
                    _save_run_state(db_path, active_run_id, run_state)
                    _write_stage_marker(
                        db_path, run_id=active_run_id, stage=norm_stage, in_flight=False
                    )
                    return {
                        "ok": True,
                        "stage": "rerank",
                        "run_id": active_run_id,
                        "fast_resume": True,
                        "skipped_reason": "fast_resume_pending_approvals",
                        "requested_jobs": 0,
                        "candidate_jobs": 0,
                        "reranked_count": 0,
                        "failed_count": 0,
                        "tier_counts": {},
                        "reranked_preview": [],
                    }
                stage3_4_summary, reranked_preview = _execute_stage3_4_step(
                    deps=deps,
                    db_path=db_path,
                    settings_path=settings_path,
                    facts_path=facts_path,
                    models_path=models_path,
                    rerank_ids=rerank_ids,
                    backup_checkpointer=backup_checkpointer,
                )
                stages_map["stage3_4_rerank"] = stage3_4_summary
                run_state["stages"] = stages_map
                _save_run_state(db_path, active_run_id, run_state)
                _write_stage_marker(
                    db_path, run_id=active_run_id, stage=norm_stage, in_flight=False
                )
                return {
                    "ok": True,
                    "stage": "rerank",
                    "run_id": active_run_id,
                    "fast_resume": False,
                    **stage3_4_summary,
                    "reranked_preview": reranked_preview,
                }

            stage6_tiers, _allow_unclear = _resolve_stage6_policy(effective_settings)
            tier_waves: tuple[tuple[str, ...], ...] = tuple((t,) for t in stage6_tiers)

            if norm_stage == "eligibility":
                if fast_resume:
                    stages_map["stage5_eligibility"] = {
                        "skipped_reason": "fast_resume_pending_approvals"
                    }
                    run_state["stages"] = stages_map
                    _save_run_state(db_path, active_run_id, run_state)
                    _write_stage_marker(
                        db_path, run_id=active_run_id, stage=norm_stage, in_flight=False
                    )
                    return {
                        "ok": True,
                        "stage": "eligibility",
                        "run_id": active_run_id,
                        "fast_resume": True,
                        "skipped_reason": "fast_resume_pending_approvals",
                        "processed_count": 0,
                        "skipped_cached": 0,
                        "failed_count": 0,
                        "verdict_counts": {"ELIGIBLE": 0, "INELIGIBLE": 0, "UNCLEAR": 0},
                        "decisions_preview": [],
                    }
                active_router = router or RuntimeModelRouter(models_path=models_path)
                s5_processed = 0
                s5_results: list[dict[str, Any]] = []
                s5_failed_jobs: list[dict[str, Any]] = []
                s5_skipped = 0
                s5_stopped_reasons: list[str] = []
                upstream_unavailable_error: str | None = None
                for wave_tiers in tier_waves:
                    stage5 = deps["run_eligibility_batch"](
                        db_path=db_path,
                        backup_path=None,
                        facts_path=facts_path,
                        settings_path=settings_path,
                        models_path=models_path,
                        tiers=wave_tiers,
                        router=active_router,
                    )
                    s5_processed += int(stage5.get("processed_count") or 0)
                    s5_skipped += int(stage5.get("skipped_cached") or 0)
                    s5_results.extend(stage5.get("results") or [])
                    s5_failed_jobs.extend(stage5.get("failed_jobs") or [])
                    if stage5.get("stopped_reason"):
                        s5_stopped_reasons.append(
                            f"Tier {','.join(wave_tiers)}: {stage5['stopped_reason']}"
                        )
                    if stage5.get("upstream_unavailable"):
                        upstream_unavailable_error = str(
                            stage5.get("stopped_reason") or "Stage 5 upstream unavailable"
                        )
                        break

                s5_summary, verdict_counts, decisions_preview = _build_stage5_summary(
                    processed=s5_processed,
                    skipped=s5_skipped,
                    failed_jobs=s5_failed_jobs,
                    stopped_reasons=s5_stopped_reasons,
                    results=s5_results,
                )
                stages_map["stage5_eligibility"] = s5_summary
                run_state["stages"] = stages_map
                run_state["_router_health"] = active_router.export_health()
                run_state["_upstream_unavailable_error"] = upstream_unavailable_error
                _save_run_state(db_path, active_run_id, run_state)
                _write_stage_marker(
                    db_path, run_id=active_run_id, stage=norm_stage, in_flight=False
                )
                return {
                    "ok": True,
                    "stage": "eligibility",
                    "run_id": active_run_id,
                    "fast_resume": False,
                    **s5_summary,
                    "upstream_warning": upstream_unavailable_error,
                    "verdict_counts": verdict_counts,
                    "decisions_preview": decisions_preview,
                }

            # norm_stage == "export"
            facts_ver = int(run_state.get("facts_version") or 1)
            pending_bundles = _collect_pending_approvals_for_mode(
                db_path=db_path,
                effective_mode=effective_mode,
                effective_settings=effective_settings,
                board_filter=board_filter,
            )
            if fast_resume:
                stages_map["stage6_export"] = {
                    "resumed_pending_count": len(pending_bundles),
                    "exported_count": len(pending_bundles),
                    "stopped_reason": "fast_resume_pending_approvals",
                }
                ended_at = _close_run_record(
                    db_path=db_path,
                    backup_path=backup_path,
                    run_id=active_run_id,
                    result_payload={
                        "facts_version": facts_ver,
                        "resumed_pending_only": True,
                        **stages_map,
                    },
                    error_text=None,
                )
                _clear_stage_marker(db_path, run_id=active_run_id)
                return {
                    "ok": True,
                    "stage": "export",
                    "dry_run": False,
                    "resumed_pending_only": True,
                    "pending_resumed_count": len(pending_bundles),
                    "run_id": active_run_id,
                    "started_at": started_at,
                    "ended_at": ended_at,
                    "mode": effective_mode,
                    "pause_for_gmail": pause_gmail,
                    "facts_version": facts_ver,
                    "max_jobs": resolved_max_jobs,
                    "approval_email_configured": bool(get_secret("APPROVAL_EMAIL")),
                    "stages": stages_map,
                    "exported_bundles": pending_bundles,
                    "blocked_jobs": [],
                }

            active_router = router or RuntimeModelRouter(models_path=models_path)
            active_router.import_health(run_state.pop("_router_health", None))
            upstream_unavailable_error = run_state.pop("_upstream_unavailable_error", None)

            s6_candidates_total = 0
            s6_attempted_total = 0
            s6_exported_bundles: list[dict[str, Any]] = []
            s6_blocked_jobs: list[dict[str, Any]] = []
            s6_failed_jobs: list[dict[str, Any]] = []
            s6_stopped_reason: str | None = None

            for wave_tiers in tier_waves:
                remaining_max_jobs = (
                    None
                    if resolved_max_jobs is None
                    else max(0, int(resolved_max_jobs) - s6_attempted_total)
                )
                if remaining_max_jobs is not None and remaining_max_jobs <= 0:
                    s6_stopped_reason = f"max_jobs reached ({resolved_max_jobs})"
                    break
                stage6 = _execute_stage6_and_export(
                    db_path=db_path,
                    out_dir=out_dir,
                    stage_backup_path=None,
                    backup_checkpointer=backup_checkpointer,
                    settings=effective_settings,
                    effective_mode=effective_mode,
                    facts_path=facts_path,
                    models_path=models_path,
                    template_md_path=template_md_path,
                    template_docx_path=template_docx_path,
                    rules_md_path=rules_md_path,
                    settings_path=settings_path,
                    max_jobs=remaining_max_jobs,
                    board_filter=board_filter,
                    tiers=wave_tiers,
                    router=active_router,
                )
                s6_candidates_total += int(stage6["candidate_count"])
                s6_attempted_total += int(stage6["attempted_count"])
                s6_exported_bundles.extend(stage6["exported_bundles"] or [])
                s6_blocked_jobs.extend(stage6["blocked_jobs"] or [])
                s6_failed_jobs.extend(stage6.get("failed_jobs") or [])
                if stage6.get("upstream_unavailable"):
                    upstream_unavailable_error = str(
                        stage6.get("stopped_reason") or "Stage 6 upstream unavailable"
                    )
                    break
                if resolved_max_jobs is not None and s6_attempted_total >= resolved_max_jobs:
                    s6_stopped_reason = f"max_jobs reached ({resolved_max_jobs})"
                    break
                if stage6.get("stopped_reason"):
                    s6_stopped_reason = str(stage6["stopped_reason"])
                    if "dailyCostCapUsd" in s6_stopped_reason:
                        break

            seen_bundle_ids = {int(b["job_id"]) for b in pending_bundles}
            merged_bundles = list(pending_bundles) + [
                b for b in s6_exported_bundles if int(b["job_id"]) not in seen_bundle_ids
            ]
            stages_map["stage6_export"] = {
                "candidate_count": s6_candidates_total,
                "attempted_count": s6_attempted_total,
                "exported_count": len(s6_exported_bundles),
                "pending_resumed_count": len(pending_bundles),
                "blocked_count": len(s6_blocked_jobs),
                "failed_count": len(s6_failed_jobs),
                "stopped_reason": s6_stopped_reason,
                "failed_jobs": s6_failed_jobs,
            }
            s5_failed_jobs = list(
                (stages_map.get("stage5_eligibility") or {}).get("failed_jobs") or []
            )
            partial_upstream_outage = bool(upstream_unavailable_error)
            if partial_upstream_outage and len(merged_bundles) == 0:
                raise UpstreamUnavailableError(upstream_unavailable_error)

            ended_at = _close_run_record(
                db_path=db_path,
                backup_path=backup_path,
                run_id=active_run_id,
                result_payload={
                    "facts_version": facts_ver,
                    "partial_upstream_outage": partial_upstream_outage,
                    **stages_map,
                },
                error_text=None,
            )
            _clear_stage_marker(db_path, run_id=active_run_id)
            return {
                "ok": True,
                "stage": "export",
                "dry_run": False,
                "resumed_pending_only": False,
                "partial_upstream_outage": partial_upstream_outage,
                "upstream_warning": upstream_unavailable_error,
                "pending_resumed_count": len(pending_bundles),
                "run_id": active_run_id,
                "started_at": started_at,
                "ended_at": ended_at,
                "mode": effective_mode,
                "pause_for_gmail": pause_gmail,
                "facts_version": facts_ver,
                "max_jobs": resolved_max_jobs,
                "approval_email_configured": bool(get_secret("APPROVAL_EMAIL")),
                "stages": stages_map,
                "exported_bundles": merged_bundles,
                "blocked_jobs": s6_blocked_jobs,
                "failed_jobs": [*s5_failed_jobs, *s6_failed_jobs],
            }
        except BaseException as exc:
            if isinstance(exc, _PipelineInterrupted):
                logger.warning("Pipeline stage=%s run=%s interrupted: %s", norm_stage, active_run_id, exc)
            else:
                logger.exception("Pipeline stage=%s run=%s failed: %s", norm_stage, active_run_id, exc)
            try:
                signal.signal(signal.SIGTERM, prev_sigterm)
                signal.signal(signal.SIGINT, prev_sigint)
                _close_run_record(
                    db_path=db_path,
                    backup_path=backup_path,
                    run_id=active_run_id,
                    result_payload=(run_state.get("stages") or None),
                    error_text=f"[{norm_stage}] {type(exc).__name__}: {exc}",
                )
            except Exception:
                logger.exception("Failed to close staged run_id=%s on error", active_run_id)
            finally:
                _clear_stage_marker(db_path, run_id=active_run_id)
            raise
        finally:
            signal.signal(signal.SIGTERM, prev_sigterm)
            signal.signal(signal.SIGINT, prev_sigint)


def record_approval(
    *,
    job_id: int,
    decision: str,
    reason: str = "",
    db_path: Path = DEFAULT_DB_PATH,
    backup_path: Path | None = DEFAULT_BACKUP_PATH,
) -> dict[str, Any]:
    """Persist human approval/rejection decision for a job's exported cover letter."""
    norm_decision = decision.strip().lower()
    if norm_decision not in VALID_DECISIONS:
        raise ValueError(
            f"Unsupported approval decision {decision!r}; expected one of {sorted(VALID_DECISIONS)}"
        )

    now_iso = utc_now_iso()
    conn = connect(db_path=db_path)
    try:
        ensure_outputs_columns(conn)
        row = conn.execute(
            """
            SELECT j.id AS job_id, j.company, j.title, j.apply_url,
                   o.id AS output_id, o.path, o.body, o.included, o.status
              FROM jobs j
              LEFT JOIN outputs o ON o.job_id = j.id AND o.kind = 'letter'
             WHERE j.id = ?
            """,
            (int(job_id),),
        ).fetchone()
        if row is None:
            raise KeyError(f"Job id={job_id} not found in ledger")
        if row["output_id"] is None:
            raise KeyError(f"No letter output row found for job id={job_id}")

        try:
            body_obj = json.loads(str(row["body"] or "{}"))
            if not isinstance(body_obj, dict):
                body_obj = {"raw_body": body_obj}
        except json.JSONDecodeError:
            body_obj = {"raw_body": str(row["body"] or "")}

        body_obj["approval_decision"] = {
            "decision": norm_decision,
            "recorded_at": now_iso,
            "reason": reason.strip(),
        }
        approved_at = now_iso if norm_decision == "approved" else None

        with conn:
            conn.execute(
                """
                UPDATE outputs
                   SET status = ?,
                       reviewed_at = ?,
                       approved_at = ?,
                       body = ?
                 WHERE id = ?
                """,
                (
                    norm_decision,
                    now_iso,
                    approved_at,
                    json.dumps(body_obj, ensure_ascii=False),
                    int(row["output_id"]),
                ),
            )

        if backup_path is not None:
            backup_ledger(conn, backup_path=backup_path)

        return {
            "ok": True,
            "job_id": int(row["job_id"]),
            "company": str(row["company"]),
            "title": str(row["title"]),
            "decision": norm_decision,
            "status": norm_decision,
            "reviewed_at": now_iso,
            "approved_at": approved_at,
            "docx_path": str(row["path"]),
        }
    finally:
        conn.close()


def _terminate_proc_group(proc: Any, *, sigterm_wait: float = 0.5) -> None:
    """Terminate a spawned subprocess group cleanly on timeout or cancellation."""
    import subprocess

    if proc.poll() is not None:
        return
    try:
        pgid = os.getpgid(proc.pid)
    except (ProcessLookupError, AttributeError):
        proc.terminate()
        return
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=sigterm_wait)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass


def run_n8n_stage_subprocess(
    extra_args: Sequence[str],
    *,
    timeout_seconds: int = 20000,
    python_exe: str = "/opt/runners/task-runner-python/.venv/bin/python",
    script_path: str = "/workspace/scripts/run_pipeline.py",
) -> dict[str, Any]:
    """Run one run_pipeline.py stage in an isolated child process group with cancel safety."""
    import subprocess
    import threading

    cmd = [
        python_exe,
        "-I",
        "-B",
        script_path,
        "--parent-pid",
        str(os.getpid()),
        "--lock-wait",
        "25",
        *[str(a) for a in extra_args],
    ]

    class _CancelSignal(BaseException):
        pass

    def _on_cancel_sig(signum: int, _frame: Any) -> None:
        raise _CancelSignal(signum)

    is_main = threading.current_thread() is threading.main_thread()
    prev_term = signal.signal(signal.SIGTERM, _on_cancel_sig) if is_main else None
    prev_int = signal.signal(signal.SIGINT, _on_cancel_sig) if is_main else None

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=(os.name != "nt"),
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_seconds)
    except subprocess.TimeoutExpired as exc:
        _terminate_proc_group(proc, sigterm_wait=3.0)
        raise RuntimeError(
            f"run_pipeline.py ({' '.join(extra_args)}) timed out after {timeout_seconds}s"
        ) from exc
    except _CancelSignal as exc:
        _terminate_proc_group(proc, sigterm_wait=0.5)
        sig = int(exc.args[0]) if exc.args else int(signal.SIGTERM)
        if is_main:
            signal.signal(sig, signal.SIG_DFL)
            os.kill(os.getpid(), sig)
        raise
    except BaseException:
        _terminate_proc_group(proc, sigterm_wait=0.5)
        raise
    finally:
        if is_main:
            try:
                signal.signal(signal.SIGTERM, prev_term)
                signal.signal(signal.SIGINT, prev_int)
            except Exception:
                pass

    if proc.returncode != 0:
        raise RuntimeError(
            f"run_pipeline.py ({' '.join(extra_args)}) failed (exit {proc.returncode}): {(stderr or '')[-1500:]}"
        )
    return dict(json.loads(stdout))


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run ZYREN JobPilot Stage 0->6+Gates+Export pipeline or record human approval."
    )
    parser.add_argument("--mode", choices=["approval", "auto"], default=None)
    parser.add_argument(
        "--board",
        action="append",
        dest="boards",
        default=None,
        help="Optional board source id to run (repeatable).",
    )
    parser.add_argument("--max-jobs", type=int, default=None)
    parser.add_argument("--max-details-per-board", type=int, default=10)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--backup-path", type=Path, default=DEFAULT_BACKUP_PATH)
    parser.add_argument("--no-backup", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--settings-path", type=Path, default=DEFAULT_SETTINGS_PATH)
    parser.add_argument("--facts-path", type=Path, default=DEFAULT_FACTS_JSON)
    parser.add_argument("--models-path", type=Path, default=DEFAULT_MODELS_PATH)
    parser.add_argument("--template-md-path", type=Path, default=DEFAULT_TEMPLATE_MD)
    parser.add_argument("--template-docx-path", type=Path, default=DEFAULT_TEMPLATE_DOCX)
    parser.add_argument("--rules-md-path", type=Path, default=DEFAULT_RULES_MD)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--parent-pid",
        type=int,
        default=None,
        help="Optional parent PID; terminate via SIGTERM on Linux if parent dies.",
    )
    parser.add_argument(
        "--lock-wait",
        type=float,
        default=0.0,
        help="Seconds to wait for single-flight pipeline lock before failing.",
    )
    parser.add_argument(
        "--force-ingest",
        action="store_true",
        help="Bypass Stage 0 cooldown checkpoints and force full Stage 0->6 execution.",
    )
    pause_group = parser.add_mutually_exclusive_group()
    pause_group.add_argument(
        "--pause-for-gmail",
        dest="pause_for_gmail",
        action="store_true",
        help="Pause on Gmail approval nodes for review-flagged bundles.",
    )
    pause_group.add_argument(
        "--no-pause-for-gmail",
        dest="pause_for_gmail",
        action="store_false",
        help="Skip Gmail approval pauses in auto mode even for review-flagged bundles.",
    )
    parser.set_defaults(pause_for_gmail=None)

    parser.add_argument(
        "--stage",
        choices=list(VALID_STAGES),
        default=None,
        help="Optional single pipeline stage for granular multi-node n8n orchestration.",
    )
    parser.add_argument(
        "--run-id",
        type=int,
        default=None,
        help="Shared run_id produced by --stage ingest for downstream staged nodes.",
    )
    parser.add_argument("--record-approval", action="store_true")
    parser.add_argument("--job-id", type=int, default=None)
    parser.add_argument("--decision", choices=["approved", "rejected"], default=None)
    parser.add_argument("--reason", type=str, default="")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    args = _parse_args(argv)
    backup_target: Path | None = None if args.no_backup else args.backup_path

    if args.record_approval:
        if args.job_id is None or not args.decision:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error": "--record-approval requires both --job-id and --decision",
                    }
                ),
                file=sys.stderr,
            )
            return 2
        res = record_approval(
            job_id=args.job_id,
            decision=args.decision,
            reason=args.reason,
            db_path=args.db_path,
            backup_path=backup_target,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.stage is not None:
        summary = run_pipeline_stage(
            stage=args.stage,
            run_id=args.run_id,
            mode=args.mode,
            pause_for_gmail=args.pause_for_gmail,
            boards=args.boards,
            max_jobs=args.max_jobs,
            max_details_per_board=args.max_details_per_board,
            db_path=args.db_path,
            backup_path=backup_target,
            out_dir=args.out_dir,
            settings_path=args.settings_path,
            facts_path=args.facts_path,
            models_path=args.models_path,
            template_md_path=args.template_md_path,
            template_docx_path=args.template_docx_path,
            rules_md_path=args.rules_md_path,
            parent_pid=args.parent_pid,
            lock_wait_seconds=args.lock_wait,
            force_ingest=args.force_ingest,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    summary = run_pipeline(
        mode=args.mode,
        pause_for_gmail=args.pause_for_gmail,
        boards=args.boards,
        max_jobs=args.max_jobs,
        max_details_per_board=args.max_details_per_board,
        db_path=args.db_path,
        backup_path=backup_target,
        out_dir=args.out_dir,
        settings_path=args.settings_path,
        facts_path=args.facts_path,
        models_path=args.models_path,
        template_md_path=args.template_md_path,
        template_docx_path=args.template_docx_path,
        rules_md_path=args.rules_md_path,
        dry_run=args.dry_run,
        parent_pid=args.parent_pid,
        lock_wait_seconds=args.lock_wait,
        force_ingest=args.force_ingest,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
