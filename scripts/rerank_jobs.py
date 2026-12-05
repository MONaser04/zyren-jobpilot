"""Stage 3 NVIDIA NIM reranking with adaptive token density, chunking, and Stage 4 tiering."""

from __future__ import annotations

import argparse
import json
import logging
import re
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Final, Sequence

import httpx

if __package__:
    from .common.envutil import require_secret
    from .common.filters import evaluate_hard_filters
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
    from .common.ratelimit import (
        NIM_TRANSIENT_STATUS_CODES,
        NimAuthError,
        NimLimiter,
        compute_retry_delay,
    )
    from .common.textnorm import normalize_text
    from .common.tokens import (
        CHARS_PER_TOKEN_FLOOR,
        CHUNK_OVERLAP_TOKENS,
        PACK_PASSAGES_PER_REQ,
        PAIR_LIMIT_TOKENS,
        RERANK_MAX_PASSAGES,
        SAFETY_MARGIN_TOKENS,
        calibrate_chars_per_token,
        compute_max_chunk_tokens,
        estimate_tokens,
        slide_window_chunks,
    )
    from .score_jobs import (
        DEFAULT_FACTS_PATH,
        DEFAULT_SETTINGS_PATH,
        QuotaExhaustedError,
        apply_stage4_tiering,
        build_profile_query,
        load_confirmed_facts,
        load_settings,
        prepare_job_chunks,
        utc_now_iso,
    )
else:
    _SCRIPTS_DIR = Path(__file__).resolve().parent
    if str(_SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS_DIR))

    from common.envutil import require_secret
    from common.filters import evaluate_hard_filters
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
    from common.ratelimit import (
        NIM_TRANSIENT_STATUS_CODES,
        NimAuthError,
        NimLimiter,
        compute_retry_delay,
    )
    from common.textnorm import normalize_text
    from common.tokens import (
        CHARS_PER_TOKEN_FLOOR,
        CHUNK_OVERLAP_TOKENS,
        PACK_PASSAGES_PER_REQ,
        PAIR_LIMIT_TOKENS,
        RERANK_MAX_PASSAGES,
        SAFETY_MARGIN_TOKENS,
        calibrate_chars_per_token,
        compute_max_chunk_tokens,
        estimate_tokens,
        slide_window_chunks,
    )
    from score_jobs import (
        DEFAULT_FACTS_PATH,
        DEFAULT_SETTINGS_PATH,
        QuotaExhaustedError,
        apply_stage4_tiering,
        build_profile_query,
        load_confirmed_facts,
        load_settings,
        prepare_job_chunks,
        utc_now_iso,
    )

logger = logging.getLogger(__name__)

DEFAULT_MODELS_PATH: Final[Path] = Path("/workspace/config/models.yaml")
NVIDIA_RERANK_URL: Final[str] = (
    "https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-rerank-8b/reranking"
)
DEFAULT_RERANK_MODEL: Final[str] = "nvidia/nemotron-3.5-rerank-8b"
MAX_400_SPLIT_ROUNDS: Final[int] = 4
MIN_SPLIT_CHARS: Final[int] = 200
RERANK_TIMEOUT_SECONDS: Final[float] = 120.0


class OverlengthRerankRequestError(RuntimeError):
    """Raised when NVIDIA NIM returns HTTP 400 (over-length passage; body may be empty)."""

    def __init__(self, status_code: int, body_text: str) -> None:
        self.status_code = status_code
        self.body_text = body_text
        label = body_text if body_text.strip() else "<empty body>"
        super().__init__(f"NVIDIA NIM HTTP {status_code} (over-length): {label}")


class InvalidRerankRequestError(RuntimeError):
    """Raised when NVIDIA NIM returns HTTP 422 (invalid request; must not chunk)."""

    def __init__(self, status_code: int, body_text: str) -> None:
        self.status_code = status_code
        self.body_text = body_text
        super().__init__(f"NVIDIA NIM HTTP {status_code} (invalid request): {body_text[:200]}")


def load_rerank_model(
    settings: dict[str, Any],
    models_path: Path = DEFAULT_MODELS_PATH,
) -> str:
    """Resolve rerank model ID from models.yaml or settings.json without external YAML deps."""
    if models_path.is_file():
        in_retrieval = False
        for raw_line in models_path.read_text(encoding="utf-8").splitlines():
            stripped = raw_line.split("#", 1)[0].strip()
            if not stripped:
                continue
            if re.match(r"^retrieval\s*:\s*$", stripped):
                in_retrieval = True
                continue
            if in_retrieval:
                if not raw_line.startswith((" ", "\t")):
                    in_retrieval = False
                    continue
                m = re.match(r"^rerank\s*:\s*(.+)$", stripped)
                if m:
                    val = m.group(1).strip().strip("'\"")
                    if val:
                        return val

    cfg_model = str(settings.get("scoring", {}).get("rerankModel") or "").strip()
    return cfg_model or DEFAULT_RERANK_MODEL


def aggregate_chunk_logits(
    logits: Sequence[float],
    *,
    policy: str = "max",
) -> float:
    """Aggregate passage-level logits to one job score using max (default) or top2_weighted."""
    if not logits:
        raise ValueError("Cannot aggregate empty chunk logits list")
    normalized = policy.strip().lower()
    if normalized == "max":
        return float(max(logits))
    if normalized == "top2_weighted":
        ordered = sorted((float(x) for x in logits), reverse=True)
        if len(ordered) == 1:
            return ordered[0]
        return float(0.7 * ordered[0] + 0.3 * ordered[1])
    raise ValueError(f"Unsupported rerank aggregation policy: {policy!r}")


def _build_job_full_text(row: sqlite3.Row | dict[str, Any]) -> str:
    """Reconstruct normalized full job text matching prepare_job_chunks."""
    return normalize_text(
        "\n".join(
            part
            for part in (
                str(row["title"] or ""),
                str(row["company"] or ""),
                str(row["description"] or ""),
                str(row["skills"] or ""),
            )
            if part
        )
    )


def _persist_job_chunks(
    conn: sqlite3.Connection,
    job_id: int,
    chunks: Sequence[str],
    *,
    chars_per_token: float = CHARS_PER_TOKEN_FLOOR,
) -> None:
    """Replace stored job_chunks rows for job_id and sync rank_state.chunk_count."""
    chunk_count = max(1, len(chunks))
    with conn:
        conn.execute("DELETE FROM job_chunks WHERE job_id = ?", (job_id,))
        for idx, chunk_text in enumerate(chunks):
            conn.execute(
                """
                INSERT INTO job_chunks (job_id, idx, text, vec, chunk_count, token_est)
                VALUES (?, ?, ?, NULL, ?, ?)
                """,
                (
                    job_id,
                    idx,
                    chunk_text,
                    chunk_count,
                    estimate_tokens(chunk_text, chars_per_token=chars_per_token),
                ),
            )
        conn.execute(
            "UPDATE rank_state SET chunk_count = ? WHERE job_id = ?",
            (chunk_count, job_id),
        )


def _mark_jobs_failed(
    conn: sqlite3.Connection,
    job_ids: Sequence[int],
    error_msg: str,
) -> None:
    """Persist unranked failure state and increment rank_attempts for failed jobs."""
    snippet = normalize_text(error_msg)[:500]
    with conn:
        for jid in job_ids:
            conn.execute(
                """
                UPDATE rank_state
                SET ranked_at = NULL,
                    rank_attempts = rank_attempts + 1,
                    last_error = ?
                WHERE job_id = ?
                """,
                (snippet, int(jid)),
            )


def post_rerank_request(
    conn: sqlite3.Connection,
    client: httpx.Client,
    headers: dict[str, str],
    *,
    query_text: str,
    passage_texts: Sequence[str],
    model: str = DEFAULT_RERANK_MODEL,
    endpoint: str = NVIDIA_RERANK_URL,
    limiter: NimLimiter | None = None,
) -> dict[str, Any]:
    """Send one bounded /reranking request governed by NimLimiter and exact NIM error map."""
    if not passage_texts:
        return {"logits": [], "prompt_tokens": 0, "usage": {}, "n_passages": 0}
    if len(passage_texts) > RERANK_MAX_PASSAGES:
        raise ValueError(
            f"passage_texts count {len(passage_texts)} exceeds maxItems={RERANK_MAX_PASSAGES}"
        )

    nim = limiter or NimLimiter()
    payload = {
        "model": model,
        "query": {"text": query_text},
        "passages": [{"text": text} for text in passage_texts],
        "truncate": "NONE",
    }

    attempt = 0
    while True:
        nim.acquire(conn)
        try:
            resp = client.post(endpoint, headers=headers, json=payload)
        except (httpx.TimeoutException, httpx.TransportError):
            if attempt < 3:
                delay = nim.backoff_delay(attempt)
                attempt += 1
                time.sleep(delay)
                continue
            raise

        nim.record_call(conn, "retrieval")

        if resp.status_code == 200:
            data = resp.json()
            rankings = list(data.get("rankings") or [])
            rankings.sort(key=lambda item: int(item.get("index", 0)))
            if len(rankings) != len(passage_texts):
                raise RuntimeError(
                    f"Rerank returned {len(rankings)} rankings for {len(passage_texts)} passages"
                )
            logits = [float(item["logit"]) for item in rankings]
            usage = dict(data.get("usage") or {})
            prompt_tokens = int(usage.get("prompt_tokens") or 0)
            return {
                "logits": logits,
                "prompt_tokens": prompt_tokens,
                "usage": usage,
                "n_passages": len(passage_texts),
            }

        if resp.status_code == 402:
            raise QuotaExhaustedError("NVIDIA NIM HTTP 402: payment or quota exhausted")

        if resp.status_code in (401, 403):
            raise NimAuthError(
                f"NVIDIA NIM HTTP {resp.status_code}: authentication/authorization failed"
            )

        if resp.status_code in NIM_TRANSIENT_STATUS_CODES:
            if attempt < 3:
                delay = compute_retry_delay(
                    attempt, retry_after_header=resp.headers.get("Retry-After")
                )
                attempt += 1
                time.sleep(delay)
                continue
            raise RuntimeError(
                f"Rerank request failed after retries: HTTP {resp.status_code}"
            )

        body_text = resp.text or ""
        if resp.status_code == 400:
            logger.warning(
                "Rerank HTTP 400 (over-length): passages=%d body=%s",
                len(passage_texts),
                body_text if body_text.strip() else "<empty body>",
            )
            raise OverlengthRerankRequestError(resp.status_code, body_text)

        if resp.status_code == 422:
            logger.error(
                "Rerank HTTP 422 (invalid request; do not chunk): passages=%d body=%s",
                len(passage_texts),
                body_text[:200],
            )
            raise InvalidRerankRequestError(resp.status_code, body_text)

        raise RuntimeError(
            f"Rerank request failed: HTTP {resp.status_code} (passages={len(passage_texts)})"
        )


def _isolate_400_items(
    conn: sqlite3.Connection,
    client: httpx.Client,
    headers: dict[str, str],
    items: Sequence[tuple[int, int, str]],
    *,
    query_text: str,
    model: str,
    endpoint: str,
    limiter: NimLimiter,
) -> list[int]:
    """Identify failing indices inside a 400-rejected passage batch (longest-first, then bisect)."""
    if len(items) <= 1:
        return [0] if items else []

    longest_idx = max(range(len(items)), key=lambda i: len(items[i][2]))
    try:
        post_rerank_request(
            conn,
            client,
            headers,
            query_text=query_text,
            passage_texts=[items[longest_idx][2]],
            model=model,
            endpoint=endpoint,
            limiter=limiter,
        )
    except OverlengthRerankRequestError:
        return [longest_idx]

    failing: list[int] = []

    def _bisect(indices: list[int]) -> None:
        if not indices:
            return
        try:
            post_rerank_request(
                conn,
                client,
                headers,
                query_text=query_text,
                passage_texts=[items[i][2] for i in indices],
                model=model,
                endpoint=endpoint,
                limiter=limiter,
            )
            return
        except OverlengthRerankRequestError:
            if len(indices) == 1:
                failing.append(indices[0])
                return
            mid = len(indices) // 2
            _bisect(indices[:mid])
            _bisect(indices[mid:])

    all_indices = list(range(len(items)))
    mid = len(all_indices) // 2
    _bisect(all_indices[:mid])
    _bisect(all_indices[mid:])
    return failing


def _split_job_chunks_for_400(
    conn: sqlite3.Connection,
    job_id: int,
    full_text: str,
    offending_len: int,
    *,
    chars_per_token: float,
) -> list[str]:
    """Split an offending job's text into smaller overlapping chunks (< offending_len)."""
    target_chars = max(MIN_SPLIT_CHARS, offending_len // 2)
    split_max_tokens = max(16, int(target_chars / max(0.5, chars_per_token)))
    split_overlap = min(CHUNK_OVERLAP_TOKENS, max(0, split_max_tokens // 4))
    new_chunks = slide_window_chunks(
        full_text,
        max_tokens=split_max_tokens,
        overlap_tokens=split_overlap,
        chars_per_token=chars_per_token,
    )
    _persist_job_chunks(conn, job_id, new_chunks, chars_per_token=chars_per_token)
    return new_chunks


def _process_packed_batch(
    conn: sqlite3.Connection,
    client: httpx.Client,
    headers: dict[str, str],
    batch_items: list[tuple[int, int, str]],
    *,
    query_text: str,
    job_full_texts: dict[int, str],
    chunks_by_job: dict[int, list[str]],
    split_rounds: dict[int, int],
    active_cpt: float,
    model: str,
    endpoint: str,
    limiter: NimLimiter,
    pack_limit: int,
    stats: dict[str, Any],
) -> tuple[dict[int, list[float]], set[int], float]:
    """Submit a packed batch and handle HTTP 400 (isolate+split+resubmit) and HTTP 422 (no chunk)."""
    sub_batches: list[list[tuple[int, int, str]]] = [list(batch_items)]
    job_logits: dict[int, list[float]] = defaultdict(list)
    failed_jobs: set[int] = set()
    safety_retries: dict[tuple[int, int], int] = {}

    while sub_batches:
        current_items = sub_batches.pop(0)
        if not current_items:
            continue
        passage_texts = [item[2] for item in current_items]
        try:
            res = post_rerank_request(
                conn,
                client,
                headers,
                query_text=query_text,
                passage_texts=passage_texts,
                model=model,
                endpoint=endpoint,
                limiter=limiter,
            )
            prompt_tokens = int(res["prompt_tokens"])
            measured_cpt = calibrate_chars_per_token(
                len(query_text),
                [len(t) for t in passage_texts],
                prompt_tokens,
            )
            if prompt_tokens > 0:
                active_cpt = min(active_cpt, measured_cpt)
            stats["request_metrics"].append(
                {
                    "n_passages": len(passage_texts),
                    "prompt_tokens": prompt_tokens,
                    "measured_chars_per_token": round(measured_cpt, 4),
                    "active_chars_per_token": round(active_cpt, 4),
                }
            )
            for (jid, _, _), logit in zip(current_items, res["logits"]):
                job_logits[jid].append(float(logit))
        except InvalidRerankRequestError as exc:
            stats["error_422_events"] += 1
            distinct_jobs = list(dict.fromkeys(item[0] for item in current_items))
            if len(distinct_jobs) == 1:
                bad_jid = distinct_jobs[0]
                err_lower = f"{exc} {getattr(exc, 'body_text', '')}".lower()
                is_safety = any(tok in err_lower for tok in ("safety", "content", "moderation"))
                if is_safety and len(current_items) > 1:
                    for single_item in reversed(current_items):
                        sub_batches.insert(0, [single_item])
                    continue
                if is_safety and len(current_items) == 1:
                    item_key = (bad_jid, current_items[0][1])
                    retry_step = safety_retries.get(item_key, 0)
                    raw_text = " ".join(current_items[0][2].split())
                    if retry_step == 0 and len(raw_text) > 1200:
                        next_text = raw_text[:1200].rstrip()
                        safety_retries[item_key] = 1
                    elif retry_step < 2 and len(raw_text) > 360:
                        next_text = raw_text[:360].rstrip()
                        safety_retries[item_key] = 2
                    else:
                        next_text = ""
                    if next_text and next_text != current_items[0][2]:
                        sub_batches.insert(0, [(bad_jid, current_items[0][1], next_text)])
                        continue
                    if job_logits.get(bad_jid):
                        logger.warning(
                            "Skipped unrecoverable content-safety rerank chunk (job_id=%d, chunk_idx=%d); keeping existing valid chunk logits",
                            bad_jid,
                            current_items[0][1],
                        )
                        continue
                _mark_jobs_failed(conn, [bad_jid], str(exc))
                failed_jobs.add(bad_jid)
                stats["failed_jobs"].append({"job_id": bad_jid, "error": str(exc)})
            else:
                # Isolate without chunking: test each whole job's unsplit passages separately.
                per_job: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
                for item in current_items:
                    per_job[item[0]].append(item)
                for djid in reversed(distinct_jobs):
                    sub_batches.insert(0, per_job[djid])
        except OverlengthRerankRequestError as exc:
            stats["fallback_400_events"] += 1
            stats["fallback_400_logs"].append(
                exc.body_text if exc.body_text.strip() else "<empty body>"
            )
            offending_indices = _isolate_400_items(
                conn,
                client,
                headers,
                current_items,
                query_text=query_text,
                model=model,
                endpoint=endpoint,
                limiter=limiter,
            )
            if not offending_indices:
                if len(current_items) > 1:
                    mid = len(current_items) // 2
                    sub_batches.insert(0, current_items[mid:])
                    sub_batches.insert(0, current_items[:mid])
                    continue
                offending_indices = [0]

            offending_by_job: dict[int, int] = {}
            for idx in offending_indices:
                ojid, _, otext = current_items[idx]
                offending_by_job[ojid] = max(offending_by_job.get(ojid, 0), len(otext))

            rebuilt_items: list[tuple[int, int, str]] = []
            handled_split_jobs: set[int] = set()
            for jid, cidx, ctxt in current_items:
                if jid not in offending_by_job:
                    rebuilt_items.append((jid, cidx, ctxt))
                    continue
                if jid in handled_split_jobs:
                    continue
                handled_split_jobs.add(jid)

                max_off_len = offending_by_job[jid]
                if split_rounds[jid] >= MAX_400_SPLIT_ROUNDS or max_off_len <= MIN_SPLIT_CHARS:
                    err_msg = f"HTTP 400: exceeded max chunk splits ({split_rounds[jid]})"
                    _mark_jobs_failed(conn, [jid], err_msg)
                    failed_jobs.add(jid)
                    stats["failed_jobs"].append({"job_id": jid, "error": err_msg})
                    continue

                new_chunks = _split_job_chunks_for_400(
                    conn,
                    jid,
                    job_full_texts[jid],
                    max_off_len,
                    chars_per_token=active_cpt,
                )
                chunks_by_job[jid] = new_chunks
                split_rounds[jid] += 1
                stats["split_jobs_on_400"].append(
                    {"job_id": jid, "round": split_rounds[jid], "new_chunk_count": len(new_chunks)}
                )
                for new_idx, new_txt in enumerate(new_chunks):
                    rebuilt_items.append((jid, new_idx, new_txt))

            if rebuilt_items:
                slices = [
                    rebuilt_items[i : i + pack_limit]
                    for i in range(0, len(rebuilt_items), pack_limit)
                ]
                for slc in reversed(slices):
                    sub_batches.insert(0, slc)

    return job_logits, failed_jobs, active_cpt


def _pack_jobs_into_batches(
    job_ids: Sequence[int],
    chunks_by_job: dict[int, list[str]],
    pack_limit: int,
) -> list[list[tuple[int, int, str]]]:
    """Pack job chunks greedily up to pack_limit per request, keeping job chunks contiguous."""
    batches: list[list[tuple[int, int, str]]] = []
    current: list[tuple[int, int, str]] = []
    for jid in job_ids:
        j_chunks = chunks_by_job[jid]
        if len(j_chunks) > pack_limit:
            if current:
                batches.append(current)
                current = []
            for start in range(0, len(j_chunks), pack_limit):
                batches.append(
                    [(jid, idx, j_chunks[idx]) for idx in range(start, min(len(j_chunks), start + pack_limit))]
                )
            continue
        if current and len(current) + len(j_chunks) > pack_limit:
            batches.append(current)
            current = []
        current.extend((jid, idx, text) for idx, text in enumerate(j_chunks))
    if current:
        batches.append(current)
    return batches


def rerank_candidates(
    *,
    db_path: Path = DEFAULT_DB_PATH,
    backup_path: Path | None = DEFAULT_BACKUP_PATH,
    settings_path: Path = DEFAULT_SETTINGS_PATH,
    facts_path: Path = DEFAULT_FACTS_PATH,
    models_path: Path = DEFAULT_MODELS_PATH,
    job_ids: Sequence[int] | None = None,
    pack_limit: int | None = None,
    limiter: NimLimiter | None = None,
    transport: httpx.BaseTransport | None = None,
    endpoint: str = NVIDIA_RERANK_URL,
    persist: bool = True,
) -> dict[str, Any]:
    """Run Stage 3 NVIDIA NIM reranking + Stage 4 relative tiering + rank_state persistence."""
    settings = load_settings(settings_path)
    scoring_cfg = settings.get("scoring", {})
    model = load_rerank_model(settings, models_path=models_path)
    agg_policy = str(settings.get("rerankAggregation") or "max").strip().lower()
    effective_pack = (
        int(pack_limit)
        if pack_limit is not None
        else min(RERANK_MAX_PASSAGES, int(scoring_cfg.get("rerankPassageThreshold", PACK_PASSAGES_PER_REQ)))
    )
    if not (1 <= effective_pack <= RERANK_MAX_PASSAGES):
        raise ValueError(f"pack_limit must be in 1..{RERANK_MAX_PASSAGES}, got {effective_pack}")

    api_key = require_secret("NVIDIA_API_KEY")
    nim = limiter or NimLimiter()
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    conn = connect(db_path=db_path)
    try:
        ensure_jobs_columns(conn)
        freshness_cfg = settings.get("freshness", {}) or {}
        max_age_days = int(freshness_cfg.get("maxAgeDays", DEFAULT_FRESHNESS_DAYS))
        tz_name = str(freshness_cfg.get("timezone", DEFAULT_TIMEZONE))
        cutoff_day = rolling_cutoff_day(max_age_days=max_age_days, tz_name=tz_name)
        expire_stale_jobs(conn, cutoff_day=cutoff_day)

        facts_version, confirmed_facts = load_confirmed_facts(conn, facts_path=facts_path)
        query_text, rank_fingerprint = build_profile_query(
            confirmed_facts, settings, facts_version=facts_version
        )
        est_query_tokens, max_chunk_tokens = compute_max_chunk_tokens(query_text)

        if job_ids:
            placeholders = ",".join("?" for _ in job_ids)
            candidate_rows = conn.execute(
                f"""
                SELECT j.id, j.company, j.title, j.description, j.skills,
                       j.posted_day, j.first_seen_at,
                       rs.rank_fingerprint, rs.ranked_at, rs.rank_attempts
                FROM jobs j
                JOIN rank_state rs ON rs.job_id = j.id
                LEFT JOIN eligibility e ON e.job_id = j.id
                WHERE j.closed_at IS NULL
                  AND (j.posted_day IS NULL OR j.posted_day = '' OR j.posted_day >= ?)
                  AND (e.verdict IS NULL OR e.verdict != 'INELIGIBLE')
                  AND j.id IN ({placeholders})
                ORDER BY CASE WHEN COALESCE(j.posted_day, '') != '' THEN 0 ELSE 1 END ASC,
                         j.posted_day DESC,
                         rs.first_seen_at ASC,
                         j.id ASC
                """,
                [cutoff_day, *[int(x) for x in job_ids]],
            ).fetchall()
        else:
            max_rank_attempts = int(settings.get("maxRankAttempts", 3))
            attempt_clause = (
                "AND COALESCE(rs.rank_attempts, 0) < ?" if max_rank_attempts > 0 else ""
            )
            params: list[Any] = [cutoff_day, rank_fingerprint]
            if max_rank_attempts > 0:
                params.append(max_rank_attempts)
            candidate_rows = conn.execute(
                f"""
                SELECT j.id, j.company, j.title, j.description, j.skills,
                       j.posted_day, j.first_seen_at,
                       rs.rank_fingerprint, rs.ranked_at, rs.rank_attempts
                FROM jobs j
                JOIN rank_state rs ON rs.job_id = j.id
                LEFT JOIN eligibility e ON e.job_id = j.id
                WHERE j.closed_at IS NULL
                  AND (j.posted_day IS NULL OR j.posted_day = '' OR j.posted_day >= ?)
                  AND (e.verdict IS NULL OR e.verdict != 'INELIGIBLE')
                  AND (rs.ranked_at IS NULL OR rs.rank_fingerprint != ?)
                  AND COALESCE(rs.last_error, '') NOT LIKE 'NVIDIA NIM HTTP 422%'
                  {attempt_clause}
                ORDER BY CASE WHEN COALESCE(j.posted_day, '') != '' THEN 0 ELSE 1 END ASC,
                         j.posted_day DESC,
                         rs.first_seen_at ASC,
                         j.id ASC
                """,
                params,
            ).fetchall()

        if not candidate_rows:
            return {
                "model": model,
                "aggregation_policy": agg_policy,
                "facts_version": facts_version,
                "rank_fingerprint": rank_fingerprint,
                "est_query_tokens": est_query_tokens,
                "max_chunk_tokens": max_chunk_tokens,
                "initial_chars_per_token": CHARS_PER_TOKEN_FLOOR,
                "adaptive_chars_per_token": CHARS_PER_TOKEN_FLOOR,
                "candidate_jobs": 0,
                "reranked_count": 0,
                "failed_count": 0,
                "fallback_400_events": 0,
                "error_422_events": 0,
                "request_metrics": [],
                "results": [],
                "failed_jobs": [],
            }

        stale_recomputed_ids = [
            int(r["id"])
            for r in candidate_rows
            if r["ranked_at"] is not None and str(r["rank_fingerprint"] or "") != rank_fingerprint
        ]
        chunks_by_job = prepare_job_chunks(
            conn, candidate_rows, max_chunk_tokens=max_chunk_tokens
        )
        job_full_texts: dict[int, str] = {}
        job_meta_map: dict[int, dict[str, Any]] = {}
        for row in candidate_rows:
            jid = int(row["id"])
            job_full_texts[jid] = _build_job_full_text(row)
            pf = evaluate_hard_filters(
                {
                    "title": row["title"],
                    "company": row["company"],
                    "description": row["description"],
                    "skills": row["skills"],
                },
                settings=settings,
            )
            job_meta_map[jid] = {
                "job_id": jid,
                "company": row["company"],
                "title": row["title"],
                "skills": row["skills"],
                "description_head": str(row["description"] or "")[:600],
                "posted_day": str(row["posted_day"] or ""),
                "first_seen_at": str(row["first_seen_at"]),
                "priority_tier": pf.priority_tier if pf.priority_tier > 0 else 3,
                "employment_kind": pf.employment_kind,
                "location_mode": pf.location_mode,
                "rank_attempts": int(row["rank_attempts"] or 0),
                "stale_recomputed": jid in stale_recomputed_ids,
            }

        remaining_ids = [int(r["id"]) for r in candidate_rows]
        split_rounds: dict[int, int] = defaultdict(int)
        all_job_logits: dict[int, list[float]] = defaultdict(list)
        all_failed_jobs: set[int] = set()
        active_cpt = CHARS_PER_TOKEN_FLOOR
        stats: dict[str, Any] = {
            "request_metrics": [],
            "fallback_400_events": 0,
            "fallback_400_logs": [],
            "split_jobs_on_400": [],
            "error_422_events": 0,
            "failed_jobs": [],
        }

        with httpx.Client(
            timeout=httpx.Timeout(RERANK_TIMEOUT_SECONDS), transport=transport
        ) as client:
            idx = 0
            while idx < len(remaining_ids):
                batches = _pack_jobs_into_batches(
                    remaining_ids[idx:], chunks_by_job, effective_pack
                )
                first_batch = batches[0]
                batch_job_count = len(dict.fromkeys(item[0] for item in first_batch))
                # If a mega-job itself spans >1 sub-batch in _pack_jobs_into_batches, consume all of its slices.
                batch_jids_ordered = list(dict.fromkeys(item[0] for item in first_batch))
                if len(batch_jids_ordered) == 1 and len(chunks_by_job[batch_jids_ordered[0]]) > effective_pack:
                    jid_mega = batch_jids_ordered[0]
                    mega_batches = [b for b in batches if all(item[0] == jid_mega for item in b)]
                    for mb in mega_batches:
                        prev_cpt = active_cpt
                        bl, fj, active_cpt = _process_packed_batch(
                            conn,
                            client,
                            headers,
                            mb,
                            query_text=query_text,
                            job_full_texts=job_full_texts,
                            chunks_by_job=chunks_by_job,
                            split_rounds=split_rounds,
                            active_cpt=active_cpt,
                            model=model,
                            endpoint=endpoint,
                            limiter=nim,
                            pack_limit=effective_pack,
                            stats=stats,
                        )
                        for k, v in bl.items():
                            all_job_logits[k].extend(v)
                        all_failed_jobs.update(fj)
                    idx += 1
                    continue

                prev_cpt = active_cpt
                bl, fj, active_cpt = _process_packed_batch(
                    conn,
                    client,
                    headers,
                    first_batch,
                    query_text=query_text,
                    job_full_texts=job_full_texts,
                    chunks_by_job=chunks_by_job,
                    split_rounds=split_rounds,
                    active_cpt=active_cpt,
                    model=model,
                    endpoint=endpoint,
                    limiter=nim,
                    pack_limit=effective_pack,
                    stats=stats,
                )
                for k, v in bl.items():
                    all_job_logits[k].extend(v)
                all_failed_jobs.update(fj)
                idx += batch_job_count

                # If observed chars/token tightened after first response, re-chunk un-sent jobs.
                if active_cpt < prev_cpt and idx < len(remaining_ids):
                    est_q_cal = estimate_tokens(query_text, chars_per_token=active_cpt)
                    max_chunk_cal = max(
                        CHUNK_OVERLAP_TOKENS + 64,
                        PAIR_LIMIT_TOKENS - est_q_cal - SAFETY_MARGIN_TOKENS,
                    )
                    for rem_jid in remaining_ids[idx:]:
                        updated_chunks = slide_window_chunks(
                            job_full_texts[rem_jid],
                            max_tokens=max_chunk_cal,
                            overlap_tokens=CHUNK_OVERLAP_TOKENS,
                            chars_per_token=active_cpt,
                        )
                        if updated_chunks != chunks_by_job[rem_jid]:
                            chunks_by_job[rem_jid] = updated_chunks
                            _persist_job_chunks(
                                conn, rem_jid, updated_chunks, chars_per_token=active_cpt
                            )

        scored_input: list[dict[str, Any]] = []
        for jid in remaining_ids:
            if jid in all_failed_jobs:
                continue
            logits = all_job_logits.get(jid)
            if not logits:
                continue
            job_score = aggregate_chunk_logits(logits, policy=agg_policy)
            scored_input.append(
                {
                    **job_meta_map[jid],
                    "chunk_count": len(chunks_by_job[jid]),
                    "chunk_logits": logits,
                    "rerank_logit": round(job_score, 6),
                    "raw_score": job_score,
                }
            )

        profile_cfg = settings.get("profile", {}) or {}
        tiered = apply_stage4_tiering(
            scored_input,
            priority_1_boost=float(scoring_cfg.get("priority1Boost", 0.25)),
            tier_a_delta=float(scoring_cfg.get("tierADeltaFromTop", 0.25)),
            tier_b_delta=float(scoring_cfg.get("tierBDeltaFromTop", 0.75)),
            enforce_track_gate=bool(scoring_cfg.get("enforceTrackGate", False)),
            primary_track_keywords=profile_cfg.get("primaryTrackKeywords"),
            secondary_track_keywords=profile_cfg.get("secondaryTrackKeywords"),
            off_track_keywords=profile_cfg.get("offTrackTitleKeywords"),
        )

        if persist and tiered:
            now_iso = utc_now_iso()
            with conn:
                for item in tiered:
                    jid = int(item["job_id"])
                    conn.execute(
                        """
                        UPDATE rank_state
                        SET rank_fingerprint = ?,
                            score = ?,
                            tier = ?,
                            chunk_count = ?,
                            ranked_at = ?,
                            last_error = NULL
                        WHERE job_id = ?
                        """,
                        (
                            rank_fingerprint,
                            float(item["composite_score"]),
                            str(item["tier"]),
                            int(item["chunk_count"]),
                            now_iso,
                            jid,
                        ),
                    )
            if backup_path is not None:
                backup_ledger(conn, backup_path=backup_path)
        elif persist and all_failed_jobs:
            if backup_path is not None:
                backup_ledger(conn, backup_path=backup_path)

        return {
            "model": model,
            "aggregation_policy": agg_policy,
            "facts_version": facts_version,
            "rank_fingerprint": rank_fingerprint,
            "est_query_tokens": est_query_tokens,
            "max_chunk_tokens": max_chunk_tokens,
            "initial_chars_per_token": CHARS_PER_TOKEN_FLOOR,
            "adaptive_chars_per_token": round(active_cpt, 4),
            "candidate_jobs": len(candidate_rows),
            "stale_recomputed_count": len(stale_recomputed_ids),
            "reranked_count": len(tiered),
            "failed_count": len(all_failed_jobs),
            "fallback_400_events": stats["fallback_400_events"],
            "fallback_400_logs": stats["fallback_400_logs"],
            "split_jobs_on_400": stats["split_jobs_on_400"],
            "error_422_events": stats["error_422_events"],
            "request_metrics": stats["request_metrics"],
            "failed_jobs": stats["failed_jobs"],
            "results": tiered,
        }
    finally:
        conn.close()


def build_parser() -> argparse.ArgumentParser:
    """Construct CLI parser for rerank_jobs.py."""
    parser = argparse.ArgumentParser(
        description="ŽYREN JobPilot Stage 3 NVIDIA NIM reranker with Stage 4 tiering."
    )
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--backup-path", type=Path, default=DEFAULT_BACKUP_PATH)
    parser.add_argument("--settings-path", type=Path, default=DEFAULT_SETTINGS_PATH)
    parser.add_argument("--facts-path", type=Path, default=DEFAULT_FACTS_PATH)
    parser.add_argument("--models-path", type=Path, default=DEFAULT_MODELS_PATH)
    parser.add_argument(
        "--job-id",
        type=int,
        action="append",
        dest="job_ids",
        default=None,
        help="Optional job ID(s) to rerank explicitly (repeatable).",
    )
    parser.add_argument(
        "--pack-size",
        type=int,
        default=None,
        help=f"Override passages-per-request packing cap (1..{RERANK_MAX_PASSAGES}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run reranking without persisting rank_state updates or backup.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Stage 3 reranking."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = build_parser().parse_args(argv)
    summary = rerank_candidates(
        db_path=args.db_path,
        backup_path=args.backup_path,
        settings_path=args.settings_path,
        facts_path=args.facts_path,
        models_path=args.models_path,
        job_ids=args.job_ids,
        pack_limit=args.pack_size,
        persist=not args.dry_run,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
