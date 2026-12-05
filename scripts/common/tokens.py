"""Conservative character/token estimation, adaptive density calibration, and zero-loss chunking."""

from __future__ import annotations

import math
from typing import Final, Sequence

CHARS_PER_TOKEN_FLOOR: Final[float] = 2.5
PAIR_LIMIT_TOKENS: Final[int] = 10240
RERANK_MAX_PASSAGES: Final[int] = 512
PACK_PASSAGES_PER_REQ: Final[int] = 480
EMBED_BATCH_RANGE: Final[tuple[int, int]] = (32, 64)
CHUNK_OVERLAP_TOKENS: Final[int] = 500
SAFETY_MARGIN_TOKENS: Final[int] = 256


def estimate_tokens(
    text: str,
    *,
    chars_per_token: float = CHARS_PER_TOKEN_FLOOR,
) -> int:
    """Conservatively estimate token count from character length."""
    if not text:
        return 0
    if chars_per_token <= 0:
        raise ValueError(f"chars_per_token must be positive, got {chars_per_token!r}")
    return math.ceil(len(text) / chars_per_token)


def calibrate_chars_per_token(
    query_len: int,
    passage_lens: Sequence[int],
    prompt_tokens: int,
    *,
    ceiling: float = CHARS_PER_TOKEN_FLOOR,
    floor: float = 0.5,
) -> float:
    """Calibrate chars/token conservatively via min(2.5, (len(query)*N + sum(passages)) / prompt_tokens)."""
    if ceiling <= 0 or floor <= 0 or floor > ceiling:
        raise ValueError("Invalid calibration bounds")
    if prompt_tokens <= 0 or not passage_lens or query_len < 0:
        return ceiling
    total_pair_chars = query_len * len(passage_lens) + sum(max(0, p) for p in passage_lens)
    if total_pair_chars <= 0:
        return ceiling
    measured = total_pair_chars / float(prompt_tokens)
    return max(floor, min(ceiling, measured))


def compute_max_chunk_tokens(
    query_text: str,
    *,
    pair_limit_tokens: int = PAIR_LIMIT_TOKENS,
    safety_margin_tokens: int = SAFETY_MARGIN_TOKENS,
    chars_per_token: float = CHARS_PER_TOKEN_FLOOR,
    overlap_tokens: int = CHUNK_OVERLAP_TOKENS,
) -> tuple[int, int]:
    """Return (est_query_tokens, max_chunk_tokens) for a fixed query within PAIR_LIMIT_TOKENS."""
    est_query_tokens = estimate_tokens(query_text, chars_per_token=chars_per_token)
    max_chunk_tokens = pair_limit_tokens - est_query_tokens - safety_margin_tokens
    if max_chunk_tokens <= overlap_tokens:
        raise ValueError(
            f"max_chunk_tokens={max_chunk_tokens} must exceed overlap_tokens={overlap_tokens} "
            f"(est_query_tokens={est_query_tokens})"
        )
    return est_query_tokens, max_chunk_tokens


def slide_window_chunks(
    text: str,
    *,
    max_tokens: int,
    overlap_tokens: int = CHUNK_OVERLAP_TOKENS,
    chars_per_token: float = CHARS_PER_TOKEN_FLOOR,
) -> list[str]:
    """Split text into overlapping chunks without truncating or skipping any character."""
    if not text:
        return [""]
    if max_tokens <= 0:
        raise ValueError(f"max_tokens must be positive, got {max_tokens!r}")
    if overlap_tokens < 0 or overlap_tokens >= max_tokens:
        raise ValueError(
            f"overlap_tokens ({overlap_tokens}) must satisfy 0 <= overlap_tokens < max_tokens ({max_tokens})"
        )
    if chars_per_token <= 0:
        raise ValueError(f"chars_per_token must be positive, got {chars_per_token!r}")

    max_chars = max(1, int(math.floor(max_tokens * chars_per_token)))
    overlap_chars = int(math.floor(overlap_tokens * chars_per_token))
    if overlap_chars >= max_chars:
        overlap_chars = max(0, max_chars // 4)

    n = len(text)
    if n <= max_chars:
        return [text]

    chunks: list[str] = []
    start = 0
    snap_margin = max(0, min(64, max_chars // 10))

    while start < n:
        raw_end = min(n, start + max_chars)
        end = raw_end
        if raw_end < n and snap_margin > 0:
            ws_pos = text.rfind(" ", raw_end - snap_margin, raw_end)
            nl_pos = text.rfind("\n", raw_end - snap_margin, raw_end)
            boundary = max(ws_pos, nl_pos)
            if boundary > start:
                end = boundary + 1  # Keep trailing delimiter so zero chars are lost.

        chunk = text[start:end]
        chunks.append(chunk)
        if end >= n:
            break

        next_start = end - overlap_chars
        if next_start <= start:
            next_start = start + 1
        elif snap_margin > 0:
            # Snap strictly at or before next_start so overlap stays >= overlap_chars.
            ws_prev = text.rfind(" ", max(start + 1, next_start - snap_margin), next_start)
            if ws_prev > start:
                next_start = ws_prev + 1
        start = next_start

    return chunks


def estimate_passage_count(
    text: str,
    *,
    max_chunk_tokens: int,
    overlap_tokens: int = CHUNK_OVERLAP_TOKENS,
    chars_per_token: float = CHARS_PER_TOKEN_FLOOR,
) -> int:
    """Fast chunk count estimate matching slide_window_chunks geometry without materializing slices."""
    if not text:
        return 1
    max_chars = max(1, int(math.floor(max_tokens_safe(max_chunk_tokens) * chars_per_token)))
    if len(text) <= max_chars:
        return 1
    overlap_chars = min(max_chars - 1, max(0, int(math.floor(overlap_tokens * chars_per_token))))
    step = max(1, max_chars - overlap_chars)
    return 1 + math.ceil((len(text) - max_chars) / float(step))


def max_tokens_safe(max_tokens: int) -> int:
    """Validate positive max_tokens bound."""
    if max_tokens <= 0:
        raise ValueError(f"max_tokens must be positive, got {max_tokens!r}")
    return max_tokens
