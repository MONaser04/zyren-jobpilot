"""Rate limiters for NVIDIA NIM (40 RPM ledger-backed) and ATS/job boards."""

from __future__ import annotations

import email.utils
import random
import sqlite3
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Final
from urllib.parse import urlsplit

import httpx

NIM_BASE_INTERVAL_SECONDS: Final[float] = 1.5
# 150-350ms jitter absorbs OS/WAL-commit wakeup variance while keeping pacing <= 40 RPM.
NIM_DEFAULT_JITTER_RANGE: Final[tuple[float, float]] = (0.15, 0.35)
# Extra cushion on idle-to-active transitions so first-commit WAL setup never clips < 1.5s.
NIM_DEFAULT_IDLE_CUSHION_SECONDS: Final[float] = 0.30
NIM_TRANSIENT_STATUS_CODES: Final[frozenset[int]] = frozenset({429, 500, 502, 503, 504})
GOOGLE_TRANSIENT_STATUS_CODES: Final[frozenset[int]] = frozenset({429, 500, 502, 503, 504})
GOOGLE_RATE_STATE_ROW_ID: Final[int] = 2
GOOGLE_DAILY_QUOTA_STATE_ID: Final[str] = "google:decisions_daily"
GOOGLE_DEFAULT_DAILY_REQUEST_CAP: Final[int] = 15000

ATS_DEFAULT_MAX_CONCURRENT: Final[int] = 2
ATS_DEFAULT_MIN_DELAY_SECONDS: Final[float] = 0.4
ATS_DEFAULT_MAX_DELAY_SECONDS: Final[float] = 0.9
ATS_DEFAULT_TIMEOUT_SECONDS: Final[float] = 10.0
ATS_DEFAULT_MAX_RETRIES: Final[int] = 3
ATS_DEFAULT_MAX_BYTES: Final[int] = 2 * 1024 * 1024  # 2 MB
ATS_DEFAULT_BLOCKED_HOSTS: Final[tuple[str, ...]] = ("linkedin.com", "indeed.com")
ATS_DEFAULT_HOST_MIN_DELAYS: Final[dict[str, float]] = {
    "service.bund.de": 30.0,
    "workingstudentjobs.de": 1.05,
    "4dayweek.io": 1.05,
}
ATS_DEFAULT_BLOCKED_PATH_PREFIXES: Final[dict[str, tuple[str, ...]]] = {
    "service.bund.de": ("/Content/DE/Stellen/Suche/",),
}
ATS_RETRYABLE_STATUS_CODES: Final[frozenset[int]] = frozenset(
    {408, 429, 500, 502, 503, 504}
)


class BlockedHostError(ValueError):
    """Raised when a URL targets a blocked job board host."""


class BlockedPathError(BlockedHostError):
    """Raised when a URL targets a disallowed path on an allowed host."""


class ResponseTooLargeError(ValueError):
    """Raised when an HTTP response exceeds the configured byte cap."""


class QuotaExhaustedError(RuntimeError):
    """Raised when NVIDIA NIM returns HTTP 402 payment or quota exhausted."""


class NimAuthError(RuntimeError):
    """Raised when NVIDIA NIM returns HTTP 401/403 authentication/authorization failure."""


class GoogleAuthError(RuntimeError):
    """Raised when Google Decisions API returns HTTP 401/403 authentication/authorization failure."""


class GoogleQuotaError(RuntimeError):
    """Raised when Google Decisions API returns HTTP 402 or quota exhaustion."""


class GoogleDailyCapReachedError(GoogleQuotaError):
    """Raised when local daily request safety cap for Google Decisions API is reached."""


@dataclass(frozen=True, slots=True)
class AtsResponse:
    """Bounded HTTP response returned by AtsLimiter."""

    url: str
    status_code: int
    headers: dict[str, str]
    content: bytes

    @property
    def text(self) -> str:
        """Decode response bytes as UTF-8 (replacing invalid sequences)."""
        return self.content.decode("utf-8", errors="replace")


class NimLimiter:
    """Cross-process SQLite-backed rate limiter enforcing <= 40 RPM across all NIM calls."""

    def __init__(
        self,
        *,
        base_interval: float = NIM_BASE_INTERVAL_SECONDS,
        jitter_range: tuple[float, float] = NIM_DEFAULT_JITTER_RANGE,
        idle_commit_cushion: float = NIM_DEFAULT_IDLE_CUSHION_SECONDS,
    ) -> None:
        if base_interval <= 0:
            raise ValueError("base_interval must be positive")
        if jitter_range[0] < 0 or jitter_range[1] < jitter_range[0]:
            raise ValueError(f"Invalid jitter_range: {jitter_range!r}")
        if idle_commit_cushion < 0:
            raise ValueError("idle_commit_cushion must be non-negative")
        self.base_interval = base_interval
        self.jitter_range = jitter_range
        self.idle_commit_cushion = idle_commit_cushion

    def acquire(self, conn: sqlite3.Connection) -> float:
        """Reserve the next NIM request slot in SQLite, release lock, then sleep until ready."""
        if conn.in_transaction:
            raise RuntimeError(
                "NimLimiter.acquire() called while a SQLite transaction is already open"
            )

        jitter = random.uniform(*self.jitter_range)
        conn.execute("BEGIN IMMEDIATE")
        try:
            row = conn.execute(
                "SELECT next_allowed_at FROM api_rate_state WHERE id = 1"
            ).fetchone()
            if row is None:
                raise RuntimeError(
                    "api_rate_state row id=1 is missing; run ledger.init_schema() first"
                )
            now = time.time()
            next_allowed = float(row[0])
            was_idle = next_allowed <= now
            ready = max(now, next_allowed)
            cushion = self.idle_commit_cushion if was_idle else 0.0
            new_next_allowed = ready + self.base_interval + jitter + cushion
            conn.execute(
                "UPDATE api_rate_state SET next_allowed_at = ? WHERE id = 1",
                (new_next_allowed,),
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise

        while True:
            remaining = ready - time.time()
            if remaining <= 0:
                break
            time.sleep(remaining)

        return ready

    @staticmethod
    def record_call(
        conn: sqlite3.Connection,
        kind: str,
        spend_usd: float = 0.0,
        *,
        utc_date: str | None = None,
    ) -> None:
        """Atomically record an LLM or retrieval call and spend in daily_spend."""
        if kind not in ("llm", "retrieval"):
            raise ValueError(f"kind must be 'llm' or 'retrieval', got {kind!r}")
        if spend_usd < 0.0:
            raise ValueError(f"spend_usd must be non-negative, got {spend_usd!r}")
        if conn.in_transaction:
            raise RuntimeError(
                "NimLimiter.record_call() called while a SQLite transaction is already open"
            )

        date_str = utc_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        llm_inc = 1 if kind == "llm" else 0
        retrieval_inc = 1 if kind == "retrieval" else 0

        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute(
                """
                INSERT INTO daily_spend (utc_date, spend_usd, llm_calls, retrieval_calls)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(utc_date) DO UPDATE SET
                    spend_usd = spend_usd + excluded.spend_usd,
                    llm_calls = llm_calls + excluded.llm_calls,
                    retrieval_calls = retrieval_calls + excluded.retrieval_calls
                """,
                (date_str, float(spend_usd), llm_inc, retrieval_inc),
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    @staticmethod
    def backoff_delay(attempt: int) -> float:
        """Compute bounded 2s -> 10s backoff for transient 429/5xx responses."""
        return compute_retry_delay(attempt, max_delay=10.0)


class GoogleLimiter:
    """Thread-safe + SQLite-backed rate and daily-request limiter for Google Decisions API."""

    def __init__(
        self,
        *,
        requests_per_minute: float = 300.0,
        tokens_per_minute: float | None = None,
        daily_request_cap: int = GOOGLE_DEFAULT_DAILY_REQUEST_CAP,
        jitter_range: tuple[float, float] = (0.01, 0.05),
        idle_commit_cushion: float = 0.02,
        max_retry_delay_s: float = 65.0,
    ) -> None:
        if requests_per_minute <= 0:
            raise ValueError("requests_per_minute must be positive")
        if tokens_per_minute is not None and tokens_per_minute <= 0:
            tokens_per_minute = None
        if daily_request_cap < 1:
            raise ValueError("daily_request_cap must be >= 1")
        if jitter_range[0] < 0 or jitter_range[1] < jitter_range[0]:
            raise ValueError(f"Invalid jitter_range: {jitter_range!r}")
        if idle_commit_cushion < 0:
            raise ValueError("idle_commit_cushion must be non-negative")
        if max_retry_delay_s <= 0:
            raise ValueError("max_retry_delay_s must be positive")
        self.requests_per_minute = float(requests_per_minute)
        self.tokens_per_minute: float | None = (
            float(tokens_per_minute) if tokens_per_minute is not None else None
        )
        self.base_interval = 60.0 / float(requests_per_minute)
        self.daily_request_cap = int(daily_request_cap)
        self.jitter_range = jitter_range
        self.idle_commit_cushion = float(idle_commit_cushion)
        self.max_retry_delay_s = float(max_retry_delay_s)
        self._pace_lock = threading.Lock()
        self._next_local_allowed_at: float = 0.0
        self._token_window: deque[tuple[float, int]] = deque()

    @staticmethod
    def _today_str(utc_date: str | None = None) -> str:
        return utc_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")

    @staticmethod
    def get_daily_usage(
        conn: sqlite3.Connection,
        *,
        utc_date: str | None = None,
    ) -> dict[str, int | str]:
        """Return today's tracked Google Decisions API request and token totals."""
        import json

        date_str = GoogleLimiter._today_str(utc_date)
        row = conn.execute(
            "SELECT daily_date, daily_requests, payload_json FROM source_state WHERE source_id = ?",
            (GOOGLE_DAILY_QUOTA_STATE_ID,),
        ).fetchone()
        if row is not None and str(row[0] or "") == date_str:
            tokens = 0
            raw_payload = str(row[2] or "")
            if raw_payload:
                try:
                    parsed = json.loads(raw_payload)
                    if isinstance(parsed, dict):
                        tokens = int(parsed.get("input_tokens", 0) or 0)
                except Exception:
                    pass
            return {
                "utc_date": date_str,
                "requests": int(row[1] or 0),
                "input_tokens": tokens,
            }
        return {"utc_date": date_str, "requests": 0, "input_tokens": 0}

    def check_daily_cap(
        self,
        conn: sqlite3.Connection,
        *,
        utc_date: str | None = None,
    ) -> dict[str, int | str]:
        """Raise GoogleDailyCapReachedError if today's request count reached daily_request_cap."""
        usage = self.get_daily_usage(conn, utc_date=utc_date)
        used = int(usage["requests"])
        if used >= self.daily_request_cap:
            raise GoogleDailyCapReachedError(
                f"Google Decisions daily request cap reached ({used}/{self.daily_request_cap})"
            )
        return usage

    def wait_local_slot(
        self,
        *,
        extra_wait_s: float = 0.0,
        estimated_tokens: int = 0,
    ) -> float:
        """Reserve next local RPM + rolling 60s TPM slot thread-safely without touching SQLite."""
        jitter = random.uniform(*self.jitter_range)
        while True:
            sleep_s = 0.0
            with self._pace_lock:
                now = time.monotonic()
                ready = max(now + max(0.0, extra_wait_s), self._next_local_allowed_at)
                tpm_cap = self.tokens_per_minute
                req_tok = 0
                if tpm_cap is not None and estimated_tokens > 0:
                    cutoff = now - 60.0
                    while self._token_window and self._token_window[0][0] <= cutoff:
                        self._token_window.popleft()
                    req_tok = min(int(estimated_tokens), int(tpm_cap))
                    used_tokens = sum(tok for _, tok in self._token_window)
                    if used_tokens + req_tok > tpm_cap and self._token_window:
                        excess = (used_tokens + req_tok) - tpm_cap
                        acc = 0
                        expire_at = now
                        for ts_item, tok_item in self._token_window:
                            acc += tok_item
                            if acc >= excess:
                                expire_at = ts_item + 60.05
                                break
                        ready = max(ready, expire_at)

                if ready <= now:
                    self._next_local_allowed_at = now + self.base_interval + jitter
                    if tpm_cap is not None and req_tok > 0:
                        self._token_window.append((now, req_tok))
                    return now
                sleep_s = ready - now
            time.sleep(min(sleep_s, 1.0))

    def push_local_cooldown(self, cooldown_s: float) -> None:
        """Push back in-process next slot after a 429/transient upstream backoff."""
        if cooldown_s <= 0:
            return
        with self._pace_lock:
            target = time.monotonic() + float(cooldown_s)
            if target > self._next_local_allowed_at:
                self._next_local_allowed_at = target

    def acquire(
        self,
        conn: sqlite3.Connection | None = None,
        *,
        utc_date: str | None = None,
    ) -> float:
        """Reserve next Google Decisions request slot in SQLite (id=2) and check daily cap."""
        if conn is None:
            return self.wait_local_slot()
        if conn.in_transaction:
            raise RuntimeError(
                "GoogleLimiter.acquire() called while a SQLite transaction is already open"
            )

        self.check_daily_cap(conn, utc_date=utc_date)
        jitter = random.uniform(*self.jitter_range)
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute(
                "INSERT OR IGNORE INTO api_rate_state (id, next_allowed_at) VALUES (?, 0.0)",
                (GOOGLE_RATE_STATE_ROW_ID,),
            )
            row = conn.execute(
                "SELECT next_allowed_at FROM api_rate_state WHERE id = ?",
                (GOOGLE_RATE_STATE_ROW_ID,),
            ).fetchone()
            now = time.time()
            next_allowed = float(row[0]) if row is not None else 0.0
            was_idle = next_allowed <= now
            ready = max(now, next_allowed)
            cushion = self.idle_commit_cushion if was_idle else 0.0
            new_next_allowed = ready + self.base_interval + jitter + cushion
            conn.execute(
                "UPDATE api_rate_state SET next_allowed_at = ? WHERE id = ?",
                (new_next_allowed, GOOGLE_RATE_STATE_ROW_ID),
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise

        while True:
            remaining = ready - time.time()
            if remaining <= 0:
                break
            time.sleep(remaining)
        return ready

    @staticmethod
    def record_call(
        conn: sqlite3.Connection,
        *,
        requests_delta: int = 1,
        input_tokens_delta: int = 0,
        utc_date: str | None = None,
    ) -> None:
        """Atomically record Google Decisions calls and tokens separately from NIM daily_spend."""
        import json

        if conn.in_transaction:
            raise RuntimeError(
                "GoogleLimiter.record_call() called while a SQLite transaction is already open"
            )
        date_str = GoogleLimiter._today_str(utc_date)
        conn.execute("BEGIN IMMEDIATE")
        try:
            row = conn.execute(
                "SELECT daily_date, daily_requests, payload_json FROM source_state WHERE source_id = ?",
                (GOOGLE_DAILY_QUOTA_STATE_ID,),
            ).fetchone()
            prev_req = 0
            prev_tok = 0
            if row is not None and str(row[0] or "") == date_str:
                prev_req = int(row[1] or 0)
                if row[2]:
                    try:
                        parsed = json.loads(str(row[2]))
                        if isinstance(parsed, dict):
                            prev_tok = int(parsed.get("input_tokens", 0) or 0)
                    except Exception:
                        pass
            new_req = max(0, prev_req + int(requests_delta))
            new_tok = max(0, prev_tok + int(input_tokens_delta))
            payload = json.dumps({"utc_date": date_str, "input_tokens": new_tok}, sort_keys=True)
            now_iso = datetime.now(timezone.utc).isoformat()
            conn.execute(
                """
                INSERT INTO source_state (source_id, daily_date, daily_requests, discovered_at, payload_json)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(source_id) DO UPDATE SET
                    daily_date = excluded.daily_date,
                    daily_requests = excluded.daily_requests,
                    discovered_at = excluded.discovered_at,
                    payload_json = excluded.payload_json
                """,
                (GOOGLE_DAILY_QUOTA_STATE_ID, date_str, new_req, now_iso, payload),
            )
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    def backoff_delay(
        self,
        attempt: int,
        *,
        retry_after_header: str | None = None,
    ) -> float:
        """Compute bounded backoff honoring Retry-After for transient 429/5xx/network errors."""
        return compute_retry_delay(
            attempt,
            retry_after_header=retry_after_header,
            base_delay=1.5,
            max_delay=self.max_retry_delay_s,
        )


def parse_retry_after(header_value: str | None, max_wait_s: float) -> float | None:
    """Parse Retry-After as numeric seconds or HTTP-date, returning clamped seconds >= 0."""
    return _parse_retry_after(header_value, max_wait_s)


def compute_retry_delay(
    attempt: int,
    *,
    retry_after_header: str | None = None,
    base_delay: float = 2.0,
    max_delay: float = 15.0,
) -> float:
    """Return bounded jittered exponential delay, honoring valid Retry-After when present."""
    if attempt < 0:
        raise ValueError("attempt must be non-negative")
    parsed_ra = _parse_retry_after(retry_after_header, max_wait_s=max_delay)
    if parsed_ra is not None:
        return parsed_ra
    return min(max_delay, base_delay * (2**attempt) + random.uniform(0.0, 0.5))


def _normalize_host(url: str) -> str:
    """Extract and validate a normalized lowercase hostname from an HTTP(S) URL."""
    parts = urlsplit(url)
    if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
        raise ValueError(f"Invalid HTTP(S) URL: {url!r}")
    return parts.hostname.lower().rstrip(".")


def _parse_retry_after(header_value: str | None, max_wait_s: float) -> float | None:
    """Parse Retry-After as numeric seconds or HTTP-date, returning seconds >= 0."""
    if not header_value:
        return None
    raw = header_value.strip()
    try:
        seconds = float(raw)
        return min(max_wait_s, max(0.0, seconds))
    except ValueError:
        pass

    try:
        dt = email.utils.parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return min(max_wait_s, max(0.0, delta))
    except (TypeError, ValueError):
        return None


class AtsLimiter:
    """Politeness limiter for ATS and company job-board HTTP requests."""

    def __init__(
        self,
        *,
        max_concurrent_per_host: int = ATS_DEFAULT_MAX_CONCURRENT,
        min_delay_s: float = ATS_DEFAULT_MIN_DELAY_SECONDS,
        max_delay_s: float = ATS_DEFAULT_MAX_DELAY_SECONDS,
        timeout_s: float = ATS_DEFAULT_TIMEOUT_SECONDS,
        max_retries: int = ATS_DEFAULT_MAX_RETRIES,
        max_bytes: int = ATS_DEFAULT_MAX_BYTES,
        blocked_hosts: tuple[str, ...] | list[str] = ATS_DEFAULT_BLOCKED_HOSTS,
        host_min_delays: dict[str, float] | None = None,
        blocked_path_prefixes: dict[str, tuple[str, ...] | list[str]] | None = None,
        max_retry_after_s: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if max_concurrent_per_host < 1:
            raise ValueError("max_concurrent_per_host must be >= 1")
        if min_delay_s < 0 or max_delay_s < min_delay_s:
            raise ValueError(f"Invalid delay bounds: ({min_delay_s}, {max_delay_s})")
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive")

        self.max_concurrent_per_host = max_concurrent_per_host
        self.min_delay_s = min_delay_s
        self.max_delay_s = max_delay_s
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.max_bytes = max_bytes
        self.blocked_hosts = tuple(h.lower().lstrip(".") for h in blocked_hosts if h)
        raw_delays = ATS_DEFAULT_HOST_MIN_DELAYS if host_min_delays is None else host_min_delays
        self.host_min_delays: dict[str, float] = {
            str(k).lower().lstrip("."): float(v)
            for k, v in raw_delays.items()
            if k and float(v) >= 0.0
        }
        raw_paths = (
            ATS_DEFAULT_BLOCKED_PATH_PREFIXES
            if blocked_path_prefixes is None
            else blocked_path_prefixes
        )
        self.blocked_path_prefixes: dict[str, tuple[str, ...]] = {
            str(k).lower().lstrip("."): tuple(str(p).lower() for p in v if p)
            for k, v in raw_paths.items()
            if k and v
        }
        self.max_retry_after_s = max_retry_after_s

        self._state_lock = threading.Lock()
        self._semaphores: dict[str, threading.Semaphore] = {}
        self._spacing_locks: dict[str, threading.Lock] = {}
        self._next_allowed_at: dict[str, float] = {}

        self._client = httpx.Client(
            timeout=httpx.Timeout(self.timeout_s),
            follow_redirects=True,
            transport=transport,
            event_hooks={"request": [self._enforce_unblocked_request]},
        )

    def close(self) -> None:
        """Close the underlying HTTPX client."""
        self._client.close()

    def __enter__(self) -> AtsLimiter:
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def is_blocked_host(self, host: str) -> bool:
        """Return True if host matches a blocked domain or any subdomain of one."""
        normalized = host.lower().rstrip(".")
        return any(
            normalized == blocked or normalized.endswith(f".{blocked}")
            for blocked in self.blocked_hosts
        )

    def _host_min_delay(self, host: str) -> float:
        normalized = host.lower().rstrip(".")
        best = self.min_delay_s
        for domain, delay in self.host_min_delays.items():
            if normalized == domain or normalized.endswith(f".{domain}"):
                if delay > best:
                    best = delay
        return best

    def is_blocked_path(self, host: str, path: str) -> bool:
        """Return True if path matches a robots-disallowed prefix for host."""
        normalized = host.lower().rstrip(".")
        lower_path = (path or "/").lower()
        for domain, prefixes in self.blocked_path_prefixes.items():
            if normalized == domain or normalized.endswith(f".{domain}"):
                if any(lower_path.startswith(prefix) for prefix in prefixes):
                    return True
        return False

    def assert_allowed_url(self, url: str) -> str:
        """Validate URL and raise BlockedHostError if host or path is disallowed."""
        host = _normalize_host(url)
        if self.is_blocked_host(host):
            raise BlockedHostError(f"Host {host!r} is blocked by AtsLimiter policy")
        path = urlsplit(url).path or "/"
        if self.is_blocked_path(host, path):
            raise BlockedPathError(
                f"Path {path!r} on host {host!r} is disallowed by AtsLimiter policy"
            )
        return host

    def _enforce_unblocked_request(self, request: httpx.Request) -> None:
        """Guard every outbound request and redirect hop against blocked hosts."""
        self.assert_allowed_url(str(request.url))

    def _get_host_primitives(
        self, host: str
    ) -> tuple[threading.Semaphore, threading.Lock]:
        with self._state_lock:
            sem = self._semaphores.get(host)
            if sem is None:
                sem = threading.Semaphore(self.max_concurrent_per_host)
                self._semaphores[host] = sem
            spacing_lock = self._spacing_locks.get(host)
            if spacing_lock is None:
                spacing_lock = threading.Lock()
                self._spacing_locks[host] = spacing_lock
            return sem, spacing_lock

    def _wait_host_slot(self, host: str, spacing_lock: threading.Lock) -> None:
        min_d = max(self.min_delay_s, self._host_min_delay(host))
        max_d = max(self.max_delay_s, min_d)
        spacing = random.uniform(min_d, max_d)
        with spacing_lock:
            now = time.monotonic()
            ready = max(now, self._next_allowed_at.get(host, 0.0))
            self._next_allowed_at[host] = ready + spacing

        while True:
            remaining = ready - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(remaining)

    def _read_bounded(
        self, response: httpx.Response, *, max_bytes: int | None = None
    ) -> bytes:
        byte_cap = self.max_bytes if max_bytes is None else max_bytes
        if byte_cap <= 0:
            raise ValueError("max_bytes must be positive")

        content_len_raw = response.headers.get("content-length")
        if content_len_raw is not None:
            try:
                if int(content_len_raw) > byte_cap:
                    raise ResponseTooLargeError(
                        f"Content-Length {content_len_raw} exceeds {byte_cap} bytes"
                    )
            except ValueError:
                pass

        chunks: list[bytes] = []
        total = 0
        for chunk in response.iter_bytes():
            total += len(chunk)
            if total > byte_cap:
                raise ResponseTooLargeError(
                    f"Response body exceeded {byte_cap} bytes cap"
                )
            chunks.append(chunk)
        return b"".join(chunks)

    def request(
        self,
        method: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        params: dict[str, str] | None = None,
        max_bytes: int | None = None,
    ) -> AtsResponse:
        """Execute a polite, bounded HTTP request with per-host limits and retries."""
        host = self.assert_allowed_url(url)
        sem, spacing_lock = self._get_host_primitives(host)

        for attempt in range(self.max_retries + 1):
            retry_delay: float | None = None
            with sem:
                self._wait_host_slot(host, spacing_lock)
                try:
                    with self._client.stream(
                        method, url, headers=headers, params=params
                    ) as resp:
                        if resp.status_code in ATS_RETRYABLE_STATUS_CODES:
                            if attempt >= self.max_retries:
                                body = self._read_bounded(resp, max_bytes=max_bytes)
                                return AtsResponse(
                                    url=str(resp.url),
                                    status_code=resp.status_code,
                                    headers=dict(resp.headers),
                                    content=body,
                                )
                            parsed_ra = _parse_retry_after(
                                resp.headers.get("retry-after"), self.max_retry_after_s
                            )
                            retry_delay = (
                                parsed_ra
                                if parsed_ra is not None
                                else min(
                                    self.max_retry_after_s,
                                    (2**attempt) * 0.5 + random.uniform(0.05, 0.25),
                                )
                            )
                        else:
                            body = self._read_bounded(resp, max_bytes=max_bytes)
                            return AtsResponse(
                                url=str(resp.url),
                                status_code=resp.status_code,
                                headers=dict(resp.headers),
                                content=body,
                            )
                except (httpx.TimeoutException, httpx.TransportError):
                    if attempt >= self.max_retries:
                        raise
                    retry_delay = min(
                        self.max_retry_after_s,
                        (2**attempt) * 0.5 + random.uniform(0.05, 0.25),
                    )

            if retry_delay is not None and retry_delay > 0:
                time.sleep(retry_delay)

        raise RuntimeError("Unreachable retry loop exit in AtsLimiter.request()")

    def get(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        params: dict[str, str] | None = None,
        max_bytes: int | None = None,
    ) -> AtsResponse:
        """Issue a polite, bounded HTTP GET request."""
        return self.request("GET", url, headers=headers, params=params, max_bytes=max_bytes)
