"""Stage 1 (conditional embeddings), Stage 2 (cosine + BM25 RRF fusion), and Stage 4 relative tiering."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
import sqlite3
import struct
import sys
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Final, Sequence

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
        QuotaExhaustedError,
        compute_retry_delay,
    )
    from .common.textnorm import normalize_text, scrub_contact_pii
    from .common.tokens import (
        CHARS_PER_TOKEN_FLOOR,
        CHUNK_OVERLAP_TOKENS,
        EMBED_BATCH_RANGE,
        PACK_PASSAGES_PER_REQ,
        compute_max_chunk_tokens,
        estimate_tokens,
        slide_window_chunks,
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
        QuotaExhaustedError,
        compute_retry_delay,
    )
    from common.textnorm import normalize_text, scrub_contact_pii
    from common.tokens import (
        CHARS_PER_TOKEN_FLOOR,
        CHUNK_OVERLAP_TOKENS,
        EMBED_BATCH_RANGE,
        PACK_PASSAGES_PER_REQ,
        compute_max_chunk_tokens,
        estimate_tokens,
        slide_window_chunks,
    )

DEFAULT_SETTINGS_PATH: Final[Path] = Path("/workspace/config/settings.json")
logger = logging.getLogger(__name__)
DEFAULT_FACTS_PATH: Final[Path] = Path("/workspace/data/facts.json")
NVIDIA_EMBEDDINGS_URL: Final[str] = "https://integrate.api.nvidia.com/v1/embeddings"
DEFAULT_EMBED_MODEL: Final[str] = "nvidia/nemotron-3.5-embed-8b"
DEFAULT_EMBED_BATCH_SIZE: Final[int] = 48  # Strictly inside EMBED_BATCH_RANGE (32..64)
EMBED_ITEM_MAX_TOKENS: Final[int] = 4096

_TOKEN_SPLIT_RE: Final[re.Pattern[str]] = re.compile(r"[a-z0-9äöüß+#]{2,}", re.UNICODE)
_COMPOUND_PART_RE: Final[re.Pattern[str]] = re.compile(r"[-/_.]+")
_DE_EN_INFLECTION_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:ungen|ung|ischen|ischer|isches|ische|ieren|ing|ed|en|er|es|e|s)$"
)


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def load_settings(settings_path: Path = DEFAULT_SETTINGS_PATH) -> dict[str, Any]:
    """Load settings.json."""
    return json.loads(settings_path.read_text(encoding="utf-8"))


def load_confirmed_facts(
    conn: sqlite3.Connection | None = None,
    *,
    facts_path: Path = DEFAULT_FACTS_PATH,
) -> tuple[int, list[dict[str, Any]]]:
    """Load confirmed facts and facts_version from SQLite first, falling back to facts.json."""
    if conn is not None:
        rows = conn.execute(
            "SELECT id, text, confirmed, source, role_id FROM facts WHERE confirmed = 1"
        ).fetchall()
        meta = conn.execute("SELECT facts_version FROM facts_meta WHERE id = 1").fetchone()
        if rows:
            version = int(meta["facts_version"]) if meta else 1
            facts = [dict(r) for r in rows]
            facts.sort(key=lambda f: int(str(f["id"]).split("-")[1]) if "-" in str(f["id"]) else 0)
            return version, facts

    payload = json.loads(facts_path.read_text(encoding="utf-8"))
    version = int(payload.get("facts_version", 1))
    facts = [f for f in payload.get("facts", []) if f.get("confirmed")]
    facts.sort(key=lambda f: int(str(f["id"]).split("-")[1]) if "-" in str(f["id"]) else 0)
    return version, facts


def build_profile_query(
    facts: Sequence[dict[str, Any]],
    settings: dict[str, Any],
    *,
    facts_version: int = 1,
) -> tuple[str, str]:
    """Build holistic profile query from settings.profile + confirmed facts and compute fingerprint."""
    profile_cfg = settings.get("profile", {}) or {}
    emp_cfg = (settings.get("filters", {}) or {}).get("employment", {}) or {}
    p1_terms = ", ".join(str(x) for x in (emp_cfg.get("priority1") or []) if str(x).strip())
    p2_terms = ", ".join(str(x) for x in (emp_cfg.get("priority2") or []) if str(x).strip())
    role_terms = "; ".join(t for t in (p1_terms, p2_terms) if t)

    header_parts: list[str] = []
    max_hours = profile_cfg.get("maxHoursPerWeek")
    if role_terms or max_hours:
        hours_note = f"up to {max_hours}h/week" if max_hours else ""
        detail = "; ".join(p for p in (role_terms, hours_note) if p)
        header_parts.append(f"Candidate Target Roles ({detail}).")
    headline = normalize_text(str(profile_cfg.get("headline") or ""))
    if headline:
        header_parts.append(f"Profile Headline: {headline}.")
    domains = [normalize_text(str(d)) for d in (profile_cfg.get("preferredDomains") or []) if str(d).strip()]
    if domains:
        header_parts.append(f"Preferred Domains: {', '.join(domains)}.")
    primary_kw = [normalize_text(str(k)) for k in (profile_cfg.get("primaryTrackKeywords") or []) if str(k).strip()]
    if primary_kw:
        header_parts.append(f"Primary Track Keywords: {', '.join(primary_kw)}.")
    secondary_kw = [normalize_text(str(k)) for k in (profile_cfg.get("secondaryTrackKeywords") or []) if str(k).strip()]
    if secondary_kw:
        header_parts.append(f"Secondary Track Keywords: {', '.join(secondary_kw)}.")

    header = " ".join(header_parts) if header_parts else "Candidate Confirmed Profile & Skills:"
    fact_lines: list[str] = []
    for f in facts:
        clean_fact = scrub_contact_pii(str(f.get("text", "")))
        if clean_fact:
            fact_lines.append(f"[{f['id']}] {clean_fact}")

    query_text = normalize_text(f"{header}\n" + "\n".join(fact_lines))
    fingerprint = hashlib.sha256(
        f"v{facts_version}:{query_text}".encode("utf-8")
    ).hexdigest()
    return query_text, fingerprint


# ---------------------------------------------------------------------------
# Vector packing & pure-Python cosine similarity
# ---------------------------------------------------------------------------


def pack_vector(vec: Sequence[float]) -> bytes:
    """Serialize float vector into compact little-endian float32 BLOB."""
    return struct.pack(f"<{len(vec)}f", *(float(x) for x in vec))


def unpack_vector(blob: bytes) -> list[float]:
    """Deserialize float32 BLOB back into Python float list."""
    if not blob:
        return []
    count = len(blob) // 4
    return list(struct.unpack(f"<{count}f", blob))


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute exact pure-Python cosine similarity using math.fsum."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = math.fsum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(math.fsum(x * x for x in a))
    norm_b = math.sqrt(math.fsum(y * y for y in b))
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def average_normalized_vectors(vectors: Sequence[Sequence[float]]) -> list[float]:
    """L2-normalize and average multiple chunk vectors (used when query > embed item limit)."""
    if not vectors:
        return []
    dim = len(vectors[0])
    acc = [0.0] * dim
    for vec in vectors:
        norm = math.sqrt(math.fsum(x * x for x in vec)) or 1.0
        for i, val in enumerate(vec):
            acc[i] += val / norm
    out_norm = math.sqrt(math.fsum(x * x for x in acc)) or 1.0
    return [x / out_norm for x in acc]


# ---------------------------------------------------------------------------
# Local BM25 + Reciprocal Rank Fusion (k=60, window=200)
# ---------------------------------------------------------------------------


def tokenize_bm25(text: str) -> list[str]:
    """Tokenize DE/EN technical and domain prose preserving compound subwords and light stems."""
    low = normalize_text(text).lower()
    raw_words = low.split()
    tokens: list[str] = []
    for raw in raw_words:
        extracted = _TOKEN_SPLIT_RE.findall(raw)
        tokens.extend(extracted)
        if _COMPOUND_PART_RE.search(raw):
            for sub in _COMPOUND_PART_RE.split(raw):
                extracted.extend(_TOKEN_SPLIT_RE.findall(sub))
                tokens.extend(_TOKEN_SPLIT_RE.findall(sub))
        for tok in extracted:
            if len(tok) >= 7:
                stemmed = _DE_EN_INFLECTION_RE.sub("", tok)
                if len(stemmed) >= 5 and stemmed != tok:
                    tokens.append(stemmed)
    return tokens


def compute_bm25_scores(
    query: str,
    documents: Sequence[str],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[float]:
    """Compute Okapi BM25 scores for query over a list of chunk/document texts."""
    n_docs = len(documents)
    if n_docs == 0:
        return []

    query_tokens = tokenize_bm25(query)
    if not query_tokens:
        return [0.0] * n_docs

    doc_tf: list[dict[str, int]] = []
    doc_lens: list[int] = []
    df: dict[str, int] = {}

    for doc in documents:
        toks = tokenize_bm25(doc)
        doc_lens.append(len(toks))
        tf: dict[str, int] = {}
        for tok in toks:
            tf[tok] = tf.get(tok, 0) + 1
        doc_tf.append(tf)
        for tok in tf:
            df[tok] = df.get(tok, 0) + 1

    avgdl = (sum(doc_lens) / float(n_docs)) or 1.0
    q_unique = set(query_tokens)

    scores: list[float] = []
    for tf, dl in zip(doc_tf, doc_lens):
        total = 0.0
        for qtok in q_unique:
            freq = tf.get(qtok, 0)
            if freq <= 0:
                continue
            doc_freq = df.get(qtok, 0)
            idf = math.log(1.0 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))
            denom = freq + k1 * (1.0 - b + b * (dl / avgdl))
            total += idf * ((freq * (k1 + 1.0)) / denom)
        scores.append(total)
    return scores


def posted_day_sort_key(posted_day: Any) -> tuple[int, int]:
    """Return sort key placing newest known YYYY-MM-DD first and unknown dates last."""
    raw = str(posted_day or "").strip()
    if len(raw) >= 10:
        digits = raw[:10].replace("-", "")
        if len(digits) == 8 and digits.isdigit():
            return (0, -int(digits))
    return (1, 0)


def rrf_fuse_jobs(
    job_ids: Sequence[int],
    cosine_scores: dict[int, float],
    bm25_scores: dict[int, float],
    first_seen_by_job: dict[int, str],
    *,
    rrf_k: int = 60,
    rank_window_size: int = 200,
    posted_day_by_job: dict[int, str] | None = None,
) -> dict[int, dict[str, Any]]:
    """Fuse job-level Cosine and BM25 rankings via Reciprocal Rank Fusion (k=60, window=200)."""
    pd_map = posted_day_by_job or {}
    cos_ranked = sorted(
        job_ids,
        key=lambda jid: (
            -cosine_scores.get(jid, 0.0),
            posted_day_sort_key(pd_map.get(jid)),
            first_seen_by_job.get(jid, ""),
            jid,
        ),
    )[:rank_window_size]
    bm25_ranked = sorted(
        job_ids,
        key=lambda jid: (
            -bm25_scores.get(jid, 0.0),
            posted_day_sort_key(pd_map.get(jid)),
            first_seen_by_job.get(jid, ""),
            jid,
        ),
    )[:rank_window_size]

    cos_rank_map = {jid: idx + 1 for idx, jid in enumerate(cos_ranked)}
    bm25_rank_map = {jid: idx + 1 for idx, jid in enumerate(bm25_ranked)}

    fused: dict[int, dict[str, Any]] = {}
    for jid in job_ids:
        c_rank = cos_rank_map.get(jid)
        b_rank = bm25_rank_map.get(jid)
        score = 0.0
        if c_rank is not None:
            score += 1.0 / (rrf_k + c_rank)
        if b_rank is not None:
            score += 1.0 / (rrf_k + b_rank)
        fused[jid] = {
            "rrf_score": score,
            "cosine_score": cosine_scores.get(jid, 0.0),
            "bm25_score": bm25_scores.get(jid, 0.0),
            "cosine_rank": c_rank,
            "bm25_rank": b_rank,
        }
    return fused


# ---------------------------------------------------------------------------
# STAGE 1 NVIDIA NIM Embeddings client (governed by NimLimiter + 413 halving)
# ---------------------------------------------------------------------------


def _compact_safety_fallbacks(text: str) -> list[str]:
    """Generate progressive sanitized shorter text candidates for single-item HTTP 422 recovery."""
    clean = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\u200b-\u200f\ufeff]", " ", str(text or "")).strip()
    if not clean:
        return []
    candidates: list[str] = []
    # Keep safe head prefix first (long technical ads sometimes trip moderation only in middle/tail).
    for limit in (1200, 360):
        piece = clean[:limit].strip()
        if piece and piece != clean and piece not in candidates:
            candidates.append(piece)
    ascii_head = clean[:300].encode("ascii", "ignore").decode("ascii").strip()
    if ascii_head and ascii_head not in candidates and ascii_head != clean:
        candidates.append(ascii_head)
    return candidates


def call_nvidia_embeddings(
    conn: sqlite3.Connection,
    texts: Sequence[str],
    *,
    input_type: str,
    model: str = DEFAULT_EMBED_MODEL,
    batch_size: int = DEFAULT_EMBED_BATCH_SIZE,
    embed_dimensions: int = 4096,
    limiter: NimLimiter | None = None,
    transport: httpx.BaseTransport | None = None,
) -> list[list[float]]:
    """Embed texts via NVIDIA NIM with NimLimiter, truncate=NONE, and 413/422 batch isolation."""
    if not texts:
        return []
    if input_type not in ("query", "passage"):
        raise ValueError(f"input_type must be 'query' or 'passage', got {input_type!r}")

    min_b, max_b = EMBED_BATCH_RANGE
    nominal_batch = max(1, min(max_b, max(min_b, batch_size) if len(texts) >= min_b else len(texts)))
    api_key = require_secret("NVIDIA_API_KEY")
    nim = limiter or NimLimiter()
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    vectors: list[list[float]] = []
    work_queue: deque[list[str]] = deque(
        list(texts[i : i + nominal_batch]) for i in range(0, len(texts), nominal_batch)
    )
    with httpx.Client(timeout=httpx.Timeout(120.0), transport=transport) as client:
        while work_queue:
            batch = work_queue.popleft()
            payload = {
                "input": batch,
                "model": model,
                "input_type": input_type,
                "encoding_format": "float",
                "truncate": "NONE",
            }
            attempt = 0
            while True:
                nim.acquire(conn)
                try:
                    resp = client.post(NVIDIA_EMBEDDINGS_URL, headers=headers, json=payload)
                except (httpx.TimeoutException, httpx.TransportError):
                    if attempt < 3:
                        delay = nim.backoff_delay(attempt)
                        attempt += 1
                        time.sleep(delay)
                        continue
                    raise
                nim.record_call(conn, "retrieval")

                if resp.status_code == 200:
                    data = resp.json().get("data", [])
                    data.sort(key=lambda d: int(d.get("index", 0)))
                    vectors.extend([list(map(float, item["embedding"])) for item in data])
                    break

                if resp.status_code in (413, 422) and len(batch) > 1:
                    mid = len(batch) // 2
                    work_queue.appendleft(batch[mid:])
                    work_queue.appendleft(batch[:mid])
                    break

                if resp.status_code == 422 and len(batch) == 1 and input_type == "passage":
                    body_low = (resp.text or "").lower()
                    is_safety = (
                        "safety" in body_low or "content" in body_low or "moderation" in body_low
                    )
                    if is_safety:
                        recovered_vec: list[float] | None = None
                        for alt_text in _compact_safety_fallbacks(batch[0]):
                            alt_payload = {**payload, "input": [alt_text]}
                            nim.acquire(conn)
                            alt_resp = client.post(NVIDIA_EMBEDDINGS_URL, headers=headers, json=alt_payload)
                            nim.record_call(conn, "retrieval")
                            if alt_resp.status_code == 200:
                                alt_data = alt_resp.json().get("data", [])
                                if alt_data:
                                    recovered_vec = list(map(float, alt_data[0]["embedding"]))
                                    logger.warning(
                                        "Recovered single-passage NVIDIA HTTP 422 via trimmed text (%d -> %d chars)",
                                        len(batch[0]),
                                        len(alt_text),
                                    )
                                    break
                        if recovered_vec is not None:
                            vectors.append(recovered_vec)
                            break
                        dim = len(vectors[-1]) if vectors else int(embed_dimensions)
                        logger.warning(
                            "Single passage rejected by NVIDIA content safety screening even after trimming; emitting zero vector (dim=%d)",
                            dim,
                        )
                        vectors.append([0.0] * dim)
                        break

                if resp.status_code == 402:
                    raise QuotaExhaustedError("NVIDIA NIM HTTP 402: payment or quota exhausted")

                if resp.status_code in (401, 403):
                    raise NimAuthError(
                        f"NVIDIA NIM HTTP {resp.status_code}: authentication/authorization failed"
                    )

                if resp.status_code in NIM_TRANSIENT_STATUS_CODES and attempt < 3:
                    delay = compute_retry_delay(
                        attempt, retry_after_header=resp.headers.get("Retry-After")
                    )
                    attempt += 1
                    time.sleep(delay)
                    continue

                raise RuntimeError(
                    f"Embeddings request failed: HTTP {resp.status_code} "
                    f"(batch={len(batch)}, input_type={input_type})"
                )

    return vectors


def get_or_compute_query_embedding(
    conn: sqlite3.Connection,
    query_text: str,
    *,
    facts_version: int,
    model: str = DEFAULT_EMBED_MODEL,
    expected_dim: int = 4096,
    embed_fn: Callable[[sqlite3.Connection, Sequence[str], str, str], list[list[float]]] | None = None,
) -> list[float]:
    """Load cached query vector by (facts_version, model, dimensions) or compute Call A."""
    row = conn.execute(
        "SELECT facts_version, embed_model, embed_dimensions, embed_vec FROM facts_meta WHERE id = 1"
    ).fetchone()
    if (
        row is not None
        and int(row["facts_version"] or 0) == facts_version
        and row["embed_model"] == model
        and row["embed_vec"] is not None
    ):
        cached = unpack_vector(bytes(row["embed_vec"]))
        if cached and (expected_dim <= 0 or len(cached) == int(row["embed_dimensions"] or len(cached))):
            return cached

    if estimate_tokens(query_text) > EMBED_ITEM_MAX_TOKENS:
        q_chunks = slide_window_chunks(
            query_text, max_tokens=EMBED_ITEM_MAX_TOKENS - 128, overlap_tokens=256
        )
    else:
        q_chunks = [query_text]

    runner = embed_fn or (
        lambda c, items, itype, m: call_nvidia_embeddings(c, items, input_type=itype, model=m)
    )
    vecs = runner(conn, q_chunks, "query", model)
    query_vec = vecs[0] if len(vecs) == 1 else average_normalized_vectors(vecs)
    blob = pack_vector(query_vec)

    with conn:
        conn.execute(
            """
            UPDATE facts_meta SET
                embed_model = ?,
                embed_dimensions = ?,
                embed_vec = ?,
                updated_at = ?
            WHERE id = 1
            """,
            (model, len(query_vec), blob, utc_now_iso()),
        )
    return query_vec


# ---------------------------------------------------------------------------
# Chunk materialization & Stage 1/2/4 orchestration
# ---------------------------------------------------------------------------


def prepare_job_chunks(
    conn: sqlite3.Connection,
    job_rows: Sequence[sqlite3.Row | dict[str, Any]],
    *,
    max_chunk_tokens: int,
) -> dict[int, list[str]]:
    """Split each job's full text using zero-loss sliding windows and persist in job_chunks."""
    chunks_by_job: dict[int, list[str]] = {}
    with conn:
        for row in job_rows:
            jid = int(row["id"])
            full_text = normalize_text(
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
            chunks = slide_window_chunks(
                full_text,
                max_tokens=max_chunk_tokens,
                overlap_tokens=CHUNK_OVERLAP_TOKENS,
                chars_per_token=CHARS_PER_TOKEN_FLOOR,
            )
            chunks_by_job[jid] = chunks
            chunk_count = len(chunks)

            existing = conn.execute(
                "SELECT idx, text FROM job_chunks WHERE job_id = ? ORDER BY idx",
                (jid,),
            ).fetchall()
            if len(existing) == chunk_count and all(
                str(existing[i]["text"]) == chunks[i] for i in range(chunk_count)
            ):
                conn.execute(
                    "UPDATE rank_state SET chunk_count = ? WHERE job_id = ?",
                    (chunk_count, jid),
                )
                continue

            conn.execute("DELETE FROM job_chunks WHERE job_id = ?", (jid,))
            for idx, chunk_text in enumerate(chunks):
                conn.execute(
                    """
                    INSERT INTO job_chunks (job_id, idx, text, vec, chunk_count, token_est)
                    VALUES (?, ?, ?, NULL, ?, ?)
                    """,
                    (jid, idx, chunk_text, chunk_count, estimate_tokens(chunk_text)),
                )
            conn.execute(
                "UPDATE rank_state SET chunk_count = ? WHERE job_id = ?",
                (chunk_count, jid),
            )
    return chunks_by_job


_GENERIC_SPAM_TITLE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)\b(?:talent\s+pool|initiativbewerbung|unsolicited\s+application)\b"
)


def _compile_kw_pattern(keywords: Sequence[str] | None) -> re.Pattern[str] | None:
    cleaned = [normalize_text(str(k)) for k in (keywords or ()) if normalize_text(str(k))]
    if not cleaned:
        return None
    joined = "|".join(re.escape(k) for k in cleaned)
    return re.compile(rf"(?i)(?<!\w)(?:{joined})(?!\w)")


def _classify_track_alignment(
    item: dict[str, Any],
    *,
    primary_re: re.Pattern[str] | None = None,
    secondary_re: re.Pattern[str] | None = None,
    off_track_re: re.Pattern[str] | None = None,
) -> tuple[str, float, str | None]:
    """Classify candidate-job track alignment from configured track keywords."""
    title = normalize_text(str(item.get("title") or ""))
    skills = normalize_text(str(item.get("skills") or ""))
    desc_head = normalize_text(str(item.get("description_head") or ""))
    combined = f"{title} {skills} {desc_head}".strip()

    title_primary = bool(primary_re.search(title)) if primary_re is not None else False
    eff_off_re = off_track_re or _GENERIC_SPAM_TITLE_RE
    off_track = bool(eff_off_re.search(title)) and not title_primary
    if off_track:
        return "off_track", -0.50, "C"

    if primary_re is None and secondary_re is None:
        return "general", 0.0, None

    if primary_re is not None and (title_primary or primary_re.search(combined)):
        return "primary_track", 0.15, None
    if secondary_re is not None and secondary_re.search(combined):
        return "secondary_track", 0.0, None
    return "unmatched", -0.35, "C"


def apply_stage4_tiering(
    scored_jobs: list[dict[str, Any]],
    *,
    priority_1_boost: float = 0.25,
    tier_a_delta: float = 0.25,
    tier_b_delta: float = 0.60,
    enforce_track_gate: bool = False,
    primary_track_keywords: Sequence[str] | None = None,
    secondary_track_keywords: Sequence[str] | None = None,
    off_track_keywords: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Assign relative batch tiers (A/B/C) using scale-invariant normalization + priority boost."""
    if not scored_jobs:
        return []

    primary_re = _compile_kw_pattern(primary_track_keywords)
    secondary_re = _compile_kw_pattern(secondary_track_keywords)
    off_re = _compile_kw_pattern(off_track_keywords)
    track_info: list[tuple[str, float, str | None]] = [
        _classify_track_alignment(
            item,
            primary_re=primary_re,
            secondary_re=secondary_re,
            off_track_re=off_re,
        )
        if enforce_track_gate
        else ("general", 0.0, None)
        for item in scored_jobs
    ]
    raw_vals = [float(item["raw_score"]) for item in scored_jobs]
    uncapped_raws = [
        float(item["raw_score"])
        for item, (_, _, cap) in zip(scored_jobs, track_info)
        if cap != "C"
    ]
    scale_pool = uncapped_raws or raw_vals
    min_raw = min(scale_pool)
    max_raw = max(scale_pool)
    span = max_raw - min_raw

    enriched: list[dict[str, Any]] = []
    for item, (track_kind, track_bonus, tier_cap) in zip(scored_jobs, track_info):
        raw = float(item["raw_score"])
        if tier_cap == "C":
            # Prevent off-track/unmatched items from inflating batch scaling or stealing Tier A/B.
            rel_norm = 0.0
        elif span > 1e-12:
            rel_norm = (raw - min_raw) / span
        else:
            rel_norm = 1.0

        prio = int(item.get("priority_tier", 3))
        if prio == 1:
            prio_bonus = priority_1_boost
        elif prio == 2:
            prio_bonus = priority_1_boost * 0.25
        else:
            prio_bonus = 0.0

        composite = rel_norm + prio_bonus + track_bonus
        if tier_cap == "C":
            composite = min(composite, -0.05)
        enriched.append(
            {
                **item,
                "track_kind": track_kind,
                "track_bonus": round(track_bonus, 6),
                "tier_cap": tier_cap,
                "rel_norm": round(rel_norm, 6),
                "priority_bonus": round(prio_bonus, 6),
                "composite_score": round(composite, 6),
            }
        )

    uncapped_composites = [
        float(x["composite_score"]) for x in enriched if x.get("tier_cap") != "C"
    ]
    best_composite = max(
        uncapped_composites or [float(x["composite_score"]) for x in enriched]
    )
    for item in enriched:
        delta = best_composite - float(item["composite_score"])
        item["delta_from_top"] = round(delta, 6)
        if item.get("tier_cap") == "C":
            item["tier"] = "C"
        elif delta <= tier_a_delta:
            item["tier"] = "A"
        elif delta <= tier_b_delta:
            item["tier"] = "B"
        else:
            item["tier"] = "C"

    enriched.sort(
        key=lambda x: (
            posted_day_sort_key(x.get("posted_day")),
            -float(x["composite_score"]),
            -float(x["raw_score"]),
            int(x.get("priority_tier", 3)),
            str(x.get("first_seen_at", "")),
            int(x.get("job_id", 0)),
        )
    )
    return enriched


def score_candidates(
    *,
    db_path: Path = DEFAULT_DB_PATH,
    backup_path: Path | None = DEFAULT_BACKUP_PATH,
    settings_path: Path = DEFAULT_SETTINGS_PATH,
    facts_path: Path = DEFAULT_FACTS_PATH,
    passage_threshold: int | None = None,
    top_n_candidates: int | None = None,
    pool_limit: int | None = None,
    embed_fn: Callable[[sqlite3.Connection, Sequence[str], str, str], list[list[float]]] | None = None,
    persist_tiers: bool = True,
) -> dict[str, Any]:
    """Run Stage 1/2/4 scoring pipeline over fresh open jobs in newest-day-first order."""
    settings = load_settings(settings_path)
    scoring_cfg = settings.get("scoring", {})
    freshness_cfg = settings.get("freshness", {}) or {}
    max_age_days = int(freshness_cfg.get("maxAgeDays", DEFAULT_FRESHNESS_DAYS))
    tz_name = str(freshness_cfg.get("timezone", DEFAULT_TIMEZONE))
    threshold = (
        int(passage_threshold)
        if passage_threshold is not None
        else int(scoring_cfg.get("rerankPassageThreshold", PACK_PASSAGES_PER_REQ))
    )
    rrf_k = int(scoring_cfg.get("rrfK", 60))
    rrf_window = int(scoring_cfg.get("rrfWindowSize", 200))
    top_n = (
        int(top_n_candidates)
        if top_n_candidates is not None
        else int(scoring_cfg.get("topNCandidates", 50))
    )
    effective_pool_limit = (
        int(pool_limit)
        if pool_limit is not None
        else int(scoring_cfg.get("scoringPoolLimit", 300))
    )
    embed_model = str(scoring_cfg.get("embedModel", DEFAULT_EMBED_MODEL))
    embed_dim = int(scoring_cfg.get("embedDimensions", 4096))

    conn = connect(db_path=db_path)
    try:
        ensure_jobs_columns(conn)
        cutoff_day = rolling_cutoff_day(max_age_days=max_age_days, tz_name=tz_name)
        expired_stale_count = expire_stale_jobs(conn, cutoff_day=cutoff_day)

        facts_version, confirmed_facts = load_confirmed_facts(conn, facts_path=facts_path)
        query_text, rank_fingerprint = build_profile_query(
            confirmed_facts, settings, facts_version=facts_version
        )
        est_query_tokens, pair_max_chunk_tokens = compute_max_chunk_tokens(query_text)
        max_chunk_tokens = min(
            pair_max_chunk_tokens,
            max(256, EMBED_ITEM_MAX_TOKENS - 128),
        )

        # Order newest calendar day first (unknown posted_day last), breaking ties by first_seen_at ASC
        candidate_rows = conn.execute(
            """
            SELECT j.id, j.company, j.title, j.description, j.skills,
                   j.posted_at, j.posted_day, j.first_seen_at,
                   rs.rank_fingerprint, rs.ranked_at, rs.rank_attempts
            FROM jobs j
            JOIN rank_state rs ON rs.job_id = j.id
            LEFT JOIN eligibility e ON e.job_id = j.id
            WHERE j.closed_at IS NULL
              AND (j.posted_day IS NULL OR j.posted_day = '' OR j.posted_day >= ?)
              AND (e.verdict IS NULL OR e.verdict != 'INELIGIBLE')
              AND (rs.ranked_at IS NULL OR rs.rank_fingerprint != ?)
            ORDER BY CASE WHEN COALESCE(j.posted_day, '') != '' THEN 0 ELSE 1 END ASC,
                     j.posted_day DESC,
                     rs.first_seen_at ASC,
                     j.id ASC
            """,
            (cutoff_day, rank_fingerprint),
        ).fetchall()

        total_pending_candidates = len(candidate_rows)
        deferred_backlog_count = 0
        if effective_pool_limit > 0 and len(candidate_rows) > effective_pool_limit:
            deferred_backlog_count = len(candidate_rows) - effective_pool_limit
            candidate_rows = candidate_rows[:effective_pool_limit]

        if not candidate_rows:
            return {
                "rank_fingerprint": rank_fingerprint,
                "facts_version": facts_version,
                "cutoff_day": cutoff_day,
                "expired_stale_count": expired_stale_count,
                "est_query_tokens": est_query_tokens,
                "max_chunk_tokens": max_chunk_tokens,
                "candidate_jobs": 0,
                "total_pending_candidates": total_pending_candidates,
                "deferred_backlog_count": deferred_backlog_count,
                "total_passages": 0,
                "passage_threshold": threshold,
                "stage1_triggered": False,
                "stage2_triggered": False,
                "selected_count": 0,
                "overflow_count": 0,
                "selected": [],
                "overflow_job_ids": [],
                "starved_escalated_ids": [],
            }

        chunks_by_job = prepare_job_chunks(
            conn, candidate_rows, max_chunk_tokens=max_chunk_tokens
        )
        total_passages = sum(len(v) for v in chunks_by_job.values())
        stage1_triggered = total_passages > threshold

        job_meta_map: dict[int, dict[str, Any]] = {}
        first_seen_map: dict[int, str] = {}
        posted_day_map: dict[int, str] = {}
        for row in candidate_rows:
            jid = int(row["id"])
            first_seen_map[jid] = str(row["first_seen_at"])
            posted_day_val = str(row["posted_day"] or "")
            posted_day_map[jid] = posted_day_val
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
                "posted_day": posted_day_val,
                "first_seen_at": str(row["first_seen_at"]),
                "priority_tier": pf.priority_tier if pf.priority_tier > 0 else 3,
                "employment_kind": pf.employment_kind,
                "location_mode": pf.location_mode,
                "chunk_count": len(chunks_by_job[jid]),
                "rank_attempts": int(row["rank_attempts"] or 0),
            }

        job_ids = [int(r["id"]) for r in candidate_rows]

        # Local BM25 always runs (cheap zero-API-call signal) over chunks
        flat_chunk_refs: list[tuple[int, int, str]] = []
        for jid in job_ids:
            for idx, txt in enumerate(chunks_by_job[jid]):
                flat_chunk_refs.append((jid, idx, txt))
        bm25_chunk_scores = compute_bm25_scores(
            query_text, [txt for _, _, txt in flat_chunk_refs]
        )
        bm25_by_job: dict[int, float] = {jid: 0.0 for jid in job_ids}
        for (jid, _, _), bscore in zip(flat_chunk_refs, bm25_chunk_scores):
            if bscore > bm25_by_job[jid]:
                bm25_by_job[jid] = bscore

        del candidate_rows, chunks_by_job, flat_chunk_refs, bm25_chunk_scores
        cosine_by_job: dict[int, float] = {jid: 0.0 for jid in job_ids}
        if stage1_triggered:
            runner = embed_fn or (
                lambda c, items, itype, m: call_nvidia_embeddings(
                    c, items, input_type=itype, model=m, embed_dimensions=embed_dim
                )
            )
            query_vec = get_or_compute_query_embedding(
                conn,
                query_text,
                facts_version=facts_version,
                model=embed_model,
                expected_dim=embed_dim,
                embed_fn=runner,
            )

            # Stream chunks in bounded SQL batches so we never materialize all vectors at once.
            to_embed: list[tuple[int, int, str]] = []
            for start in range(0, len(job_ids), 400):
                batch_ids = job_ids[start : start + 400]
                placeholders = ",".join("?" for _ in batch_ids)
                cur = conn.execute(
                    f"""
                    SELECT
                        job_id,
                        idx,
                        CASE WHEN vec IS NOT NULL AND embed_model = ? THEN NULL ELSE text END AS text,
                        vec,
                        embed_model
                    FROM job_chunks
                    WHERE job_id IN ({placeholders})
                    """,
                    [embed_model, *batch_ids],
                )
                try:
                    for cr in cur:
                        c_jid = int(cr["job_id"])
                        if cr["vec"] is not None and cr["embed_model"] == embed_model:
                            csim = cosine_similarity(query_vec, unpack_vector(bytes(cr["vec"])))
                            if csim > cosine_by_job[c_jid]:
                                cosine_by_job[c_jid] = csim
                        else:
                            to_embed.append((c_jid, int(cr["idx"]), str(cr["text"])))
                finally:
                    cur.close()

            # Embed and commit in incremental slices so partial API progress is never lost on errors.
            persist_slice = 96
            for p_start in range(0, len(to_embed), persist_slice):
                chunk_slice = to_embed[p_start : p_start + persist_slice]
                new_vecs = runner(conn, [x[2] for x in chunk_slice], "passage", embed_model)
                if len(new_vecs) != len(chunk_slice):
                    raise RuntimeError(
                        f"Embedder returned {len(new_vecs)} vectors for {len(chunk_slice)} passages"
                    )
                with conn:
                    for (c_jid, c_idx, _), vec in zip(chunk_slice, new_vecs):
                        csim = cosine_similarity(query_vec, vec)
                        if csim > cosine_by_job[c_jid]:
                            cosine_by_job[c_jid] = csim
                        conn.execute(
                            """
                            UPDATE job_chunks
                            SET vec = ?, embed_model = ?, dimensions = ?
                            WHERE job_id = ? AND idx = ?
                            """,
                            (pack_vector(vec), embed_model, len(vec), c_jid, c_idx),
                        )
                del new_vecs
            del to_embed

            fused = rrf_fuse_jobs(
                job_ids,
                cosine_by_job,
                bm25_by_job,
                first_seen_map,
                rrf_k=rrf_k,
                rank_window_size=rrf_window,
                posted_day_by_job=posted_day_map,
            )
            scored_input = [
                {
                    **job_meta_map[jid],
                    "raw_score": fused[jid]["rrf_score"],
                    **fused[jid],
                }
                for jid in job_ids
            ]
        else:
            scored_input = [
                {
                    **job_meta_map[jid],
                    "raw_score": bm25_by_job[jid],
                    "rrf_score": None,
                    "cosine_score": None,
                    "bm25_score": bm25_by_job[jid],
                    "cosine_rank": None,
                    "bm25_rank": None,
                }
                for jid in job_ids
            ]

        profile_cfg = settings.get("profile", {}) or {}
        tiered = apply_stage4_tiering(
            scored_input,
            priority_1_boost=float(scoring_cfg.get("priority1Boost", 0.25)),
            tier_a_delta=float(scoring_cfg.get("tierADeltaFromTop", 0.25)),
            tier_b_delta=float(scoring_cfg.get("tierBDeltaFromTop", 0.60)),
            enforce_track_gate=bool(scoring_cfg.get("enforceTrackGate", False)),
            primary_track_keywords=profile_cfg.get("primaryTrackKeywords"),
            secondary_track_keywords=profile_cfg.get("secondaryTrackKeywords"),
            off_track_keywords=profile_cfg.get("offTrackTitleKeywords"),
        )

        # Newest-day-first top-N selection: never let older-day starved items preempt newer days
        starved_escalated_ids: list[int] = []
        if stage1_triggered and top_n > 0 and len(tiered) > top_n:
            selected = [dict(item) for item in tiered[:top_n]]
            selected_ids = {int(item["job_id"]) for item in selected}
            overflow_ids = [jid for jid in job_ids if jid not in selected_ids]
        else:
            selected = tiered
            selected_ids = {int(x["job_id"]) for x in selected}
            overflow_ids = []

        if persist_tiers:
            now_iso = utc_now_iso()
            with conn:
                for item in selected:
                    jid = int(item["job_id"])
                    conn.execute(
                        """
                        UPDATE rank_state
                        SET rank_fingerprint = ?,
                            score = ?,
                            tier = ?,
                            ranked_at = ?
                        WHERE job_id = ?
                        """,
                        (
                            rank_fingerprint,
                            float(item["composite_score"]),
                            str(item["tier"]),
                            now_iso,
                            jid,
                        ),
                    )
                for ojid in overflow_ids:
                    conn.execute(
                        """
                        UPDATE rank_state
                        SET ranked_at = NULL,
                            rank_attempts = rank_attempts + 1
                        WHERE job_id = ?
                        """,
                        (ojid,),
                    )
            if backup_path is not None:
                backup_ledger(conn, backup_path=backup_path)

        return {
            "rank_fingerprint": rank_fingerprint,
            "facts_version": facts_version,
            "cutoff_day": cutoff_day,
            "expired_stale_count": expired_stale_count,
            "est_query_tokens": est_query_tokens,
            "max_chunk_tokens": max_chunk_tokens,
            "candidate_jobs": len(job_ids),
            "total_pending_candidates": total_pending_candidates,
            "deferred_backlog_count": deferred_backlog_count,
            "total_passages": total_passages,
            "passage_threshold": threshold,
            "stage1_triggered": stage1_triggered,
            "stage2_triggered": stage1_triggered,
            "selected_count": len(selected),
            "overflow_count": len(overflow_ids),
            "overflow_job_ids": overflow_ids,
            "starved_escalated_ids": starved_escalated_ids,
            "selected": selected,
        }
    finally:
        conn.close()


def build_parser() -> argparse.ArgumentParser:
    """Construct CLI parser for score_jobs.py."""
    parser = argparse.ArgumentParser(
        description="ŽYREN JobPilot Stage 1/2/4 candidate scoring & tiering."
    )
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--backup-path", type=Path, default=DEFAULT_BACKUP_PATH)
    parser.add_argument("--settings-path", type=Path, default=DEFAULT_SETTINGS_PATH)
    parser.add_argument("--facts-path", type=Path, default=DEFAULT_FACTS_PATH)
    parser.add_argument("--passage-threshold", type=int, default=None)
    parser.add_argument("--top-n", type=int, default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute scores without updating rank_state or backup.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Stage 1/2/4 scoring."""
    args = build_parser().parse_args(argv)
    summary = score_candidates(
        db_path=args.db_path,
        backup_path=args.backup_path,
        settings_path=args.settings_path,
        facts_path=args.facts_path,
        passage_threshold=args.passage_threshold,
        top_n_candidates=args.top_n,
        persist_tiers=not args.dry_run,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
