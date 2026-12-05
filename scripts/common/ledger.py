"""SQLite ledger connection, schema initialization, and atomic backup utilities."""

from __future__ import annotations

import email.utils
import json
import logging
import os
import re
import sqlite3
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Final
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)

SQLITE_MIN_VERSION: Final[tuple[int, ...]] = (3, 51, 3)
BUSY_TIMEOUT_MS: Final[int] = 15000
DEFAULT_TIMEZONE: Final[str] = "Europe/Berlin"
DEFAULT_FRESHNESS_DAYS: Final[int] = 30

_DATE_ONLY_RE: Final[re.Pattern[str]] = re.compile(r"^(\d{4}-\d{2}-\d{2})$")
_NUMERIC_RE: Final[re.Pattern[str]] = re.compile(r"^-?\d+(?:\.\d+)?$")

DEFAULT_DB_PATH: Final[Path] = Path("/data/sqlite/jobs_ledger.sqlite")
DEFAULT_BACKUP_PATH: Final[Path] = Path(
    "/workspace/data/backup/jobs_ledger_backup.sqlite"
)

EXPECTED_TABLES: Final[tuple[str, ...]] = (
    "jobs",
    "job_listings",
    "job_chunks",
    "facts",
    "facts_meta",
    "rank_state",
    "eligibility",
    "api_rate_state",
    "daily_spend",
    "outputs",
    "output_facts",
    "runs",
    "source_state",
)

SCHEMA_SQL: Final[str] = """
CREATE TABLE IF NOT EXISTS jobs (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    apply_url_key       TEXT NOT NULL UNIQUE,
    apply_url           TEXT NOT NULL,
    title_key           TEXT NOT NULL,
    company             TEXT NOT NULL,
    title               TEXT NOT NULL,
    description         TEXT NOT NULL,
    skills              TEXT NOT NULL DEFAULT '',
    posted_at           TEXT,
    posted_day          TEXT,
    first_seen_at       TEXT NOT NULL,
    closed_at           TEXT,
    origin              TEXT NOT NULL,
    liveness_status     INTEGER,
    liveness_checked_at TEXT,
    valid_through       TEXT
);

CREATE INDEX IF NOT EXISTS idx_jobs_title_key ON jobs(title_key);
CREATE INDEX IF NOT EXISTS idx_jobs_closed_at ON jobs(closed_at);
CREATE INDEX IF NOT EXISTS idx_jobs_first_seen_at ON jobs(first_seen_at);

CREATE TABLE IF NOT EXISTS job_listings (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id        INTEGER NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    source_id     TEXT NOT NULL,
    external_id   TEXT NOT NULL,
    listing_url   TEXT,
    first_seen_at TEXT NOT NULL,
    last_seen_at  TEXT NOT NULL,
    closed_at     TEXT,
    UNIQUE(source_id, external_id)
);

CREATE INDEX IF NOT EXISTS idx_job_listings_job_id ON job_listings(job_id);

CREATE TABLE IF NOT EXISTS job_chunks (
    job_id      INTEGER NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    idx         INTEGER NOT NULL CHECK (idx >= 0),
    text        TEXT NOT NULL,
    vec         BLOB,
    chunk_count INTEGER NOT NULL CHECK (chunk_count >= 1),
    embed_model TEXT,
    dimensions  INTEGER,
    token_est   INTEGER,
    PRIMARY KEY (job_id, idx)
);

CREATE TABLE IF NOT EXISTS facts (
    id           TEXT PRIMARY KEY,
    text         TEXT NOT NULL,
    confirmed    INTEGER NOT NULL DEFAULT 0 CHECK (confirmed IN (0, 1)),
    source       TEXT NOT NULL DEFAULT '',
    role_id      TEXT,
    content_hash TEXT,
    updated_at   TEXT
);

CREATE INDEX IF NOT EXISTS idx_facts_confirmed ON facts(confirmed);

CREATE TABLE IF NOT EXISTS facts_meta (
    id               INTEGER PRIMARY KEY CHECK (id = 1),
    facts_version    INTEGER NOT NULL DEFAULT 0 CHECK (facts_version >= 0),
    facts_blob_hash  TEXT NOT NULL DEFAULT '',
    embed_model      TEXT,
    embed_dimensions INTEGER,
    embed_vec        BLOB,
    updated_at       TEXT
);

CREATE TABLE IF NOT EXISTS rank_state (
    job_id           INTEGER PRIMARY KEY REFERENCES jobs(id) ON DELETE CASCADE,
    rank_fingerprint TEXT NOT NULL DEFAULT '',
    score            REAL,
    tier             TEXT,
    chunk_count      INTEGER NOT NULL DEFAULT 1 CHECK (chunk_count >= 1),
    ranked_at        TEXT,
    first_seen_at    TEXT NOT NULL,
    rank_attempts    INTEGER NOT NULL DEFAULT 0 CHECK (rank_attempts >= 0),
    last_error       TEXT
);

CREATE INDEX IF NOT EXISTS idx_rank_state_queue
    ON rank_state(ranked_at, first_seen_at);

CREATE TABLE IF NOT EXISTS eligibility (
    job_id            INTEGER PRIMARY KEY REFERENCES jobs(id) ON DELETE CASCADE,
    verdict           TEXT NOT NULL CHECK (verdict IN ('ELIGIBLE', 'INELIGIBLE', 'UNCLEAR')),
    quote             TEXT,
    quote_hash        TEXT,
    requirements_json TEXT,
    fingerprint       TEXT NOT NULL,
    chunk_count       INTEGER NOT NULL DEFAULT 1 CHECK (chunk_count >= 1),
    rank_attempts     INTEGER NOT NULL DEFAULT 0 CHECK (rank_attempts >= 0),
    updated_at        TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_eligibility_verdict ON eligibility(verdict);

CREATE TABLE IF NOT EXISTS api_rate_state (
    id              INTEGER PRIMARY KEY CHECK (id = 1),
    next_allowed_at REAL NOT NULL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS daily_spend (
    utc_date        TEXT PRIMARY KEY,
    spend_usd       REAL NOT NULL DEFAULT 0.0 CHECK (spend_usd >= 0.0),
    llm_calls       INTEGER NOT NULL DEFAULT 0 CHECK (llm_calls >= 0),
    retrieval_calls INTEGER NOT NULL DEFAULT 0 CHECK (retrieval_calls >= 0),
    ai_passes       INTEGER NOT NULL DEFAULT 0 CHECK (ai_passes >= 0)
);

CREATE TABLE IF NOT EXISTS outputs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id      INTEGER NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    kind        TEXT NOT NULL DEFAULT 'letter',
    path        TEXT NOT NULL,
    included    INTEGER NOT NULL DEFAULT 0 CHECK (included IN (0, 1)),
    body        TEXT NOT NULL DEFAULT '',
    status      TEXT,
    reviewed_at TEXT,
    approved_at TEXT,
    created_at  TEXT NOT NULL,
    UNIQUE(job_id, kind)
);

CREATE INDEX IF NOT EXISTS idx_outputs_job_id ON outputs(job_id);

CREATE TABLE IF NOT EXISTS output_facts (
    output_id          INTEGER NOT NULL REFERENCES outputs(id) ON DELETE CASCADE,
    fact_id            TEXT NOT NULL,
    fact_text_snapshot TEXT NOT NULL,
    PRIMARY KEY (output_id, fact_id)
);

CREATE TABLE IF NOT EXISTS runs (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL,
    ended_at   TEXT,
    mode       TEXT NOT NULL,
    result     TEXT,
    error      TEXT
);

CREATE INDEX IF NOT EXISTS idx_runs_started_at ON runs(started_at);

CREATE TABLE IF NOT EXISTS source_state (
    source_id      TEXT PRIMARY KEY,
    daily_date     TEXT NOT NULL DEFAULT '',
    daily_requests INTEGER NOT NULL DEFAULT 0 CHECK (daily_requests >= 0),
    discovered_at  TEXT,
    payload_json   TEXT NOT NULL DEFAULT ''
);
"""


def parse_sqlite_version(version_str: str = sqlite3.sqlite_version) -> tuple[int, ...]:
    """Parse an X.Y.Z SQLite version string into a numeric tuple."""
    return tuple(map(int, version_str.split(".")))


def assert_sqlite_version() -> tuple[int, ...]:
    """Enforce SQLite >= 3.51.3 to avoid the WAL-reset corruption bug."""
    version_tuple = parse_sqlite_version(sqlite3.sqlite_version)
    if version_tuple < SQLITE_MIN_VERSION:
        raise RuntimeError(
            f"SQLite {sqlite3.sqlite_version} < {'.'.join(map(str, SQLITE_MIN_VERSION))}: "
            "WAL-reset corruption bug present"
        )
    return version_tuple


def connect(
    db_path: str | os.PathLike[str] | None = None,
    *,
    require_wal: bool = True,
) -> sqlite3.Connection:
    """Open a durable WAL-mode SQLite connection to the jobs ledger."""
    assert_sqlite_version()

    target = Path(db_path) if db_path is not None else DEFAULT_DB_PATH
    if str(target) != ":memory:":
        target.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(str(target), timeout=BUSY_TIMEOUT_MS / 1000.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute(f"PRAGMA busy_timeout={BUSY_TIMEOUT_MS}")
        conn.execute("PRAGMA foreign_keys=ON")
        row = conn.execute("PRAGMA journal_mode").fetchone()
        journal_mode = str(row[0]).lower() if row is not None else ""
        if journal_mode != "wal":
            row = conn.execute("PRAGMA journal_mode=WAL").fetchone()
            journal_mode = str(row[0]).lower() if row is not None else ""
        if journal_mode != "wal":
            msg = f"Expected PRAGMA journal_mode='wal', got {journal_mode!r} for {target}"
            if require_wal:
                raise RuntimeError(msg)
            logger.warning("%s; falling back to single-writer mode", msg)
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA cache_size=-2000")
        conn.execute("PRAGMA temp_store=FILE")
    except Exception:
        conn.close()
        raise

    return conn


def normalize_posted_at(
    raw_value: Any,
    *,
    tz_name: str = DEFAULT_TIMEZONE,
) -> tuple[str | None, str | None]:
    """Normalize a publication timestamp/date into (canonical_str, YYYY-MM-DD in tz_name)."""
    if raw_value is None:
        return None, None

    target_tz = ZoneInfo(tz_name)
    dt: datetime | None = None

    if isinstance(raw_value, bool):
        return None, None

    if isinstance(raw_value, (int, float)):
        epoch = float(raw_value)
        if epoch > 1e12:
            epoch /= 1000.0
        if epoch <= 0:
            return None, None
        dt = datetime.fromtimestamp(epoch, tz=timezone.utc).astimezone(target_tz)
        return dt.isoformat(), dt.date().isoformat()

    raw_str = str(raw_value).strip()
    if not raw_str:
        return None, None

    date_only = _DATE_ONLY_RE.match(raw_str)
    if date_only:
        day_str = date_only.group(1)
        return day_str, day_str

    if _NUMERIC_RE.match(raw_str):
        try:
            epoch = float(raw_str)
            if epoch > 1e12:
                epoch /= 1000.0
            if epoch > 0:
                dt = datetime.fromtimestamp(epoch, tz=timezone.utc).astimezone(target_tz)
                return dt.isoformat(), dt.date().isoformat()
        except (OSError, OverflowError, ValueError):
            pass

    iso_candidate = raw_str
    if iso_candidate.endswith(" UTC"):
        iso_candidate = iso_candidate[:-4].strip() + "+00:00"
    elif iso_candidate.endswith("Z"):
        iso_candidate = iso_candidate[:-1] + "+00:00"

    try:
        dt = datetime.fromisoformat(iso_candidate)
    except ValueError:
        try:
            dt = email.utils.parsedate_to_datetime(raw_str)
        except (TypeError, ValueError):
            dt = None

    if dt is None:
        prefix = raw_str[:10]
        if _DATE_ONLY_RE.match(prefix):
            return raw_str, prefix
        return raw_str, None

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    local_dt = dt.astimezone(target_tz)
    return local_dt.isoformat(), local_dt.date().isoformat()


def rolling_cutoff_day(
    now: datetime | str | None = None,
    *,
    max_age_days: int = DEFAULT_FRESHNESS_DAYS,
    tz_name: str = DEFAULT_TIMEZONE,
) -> str:
    """Compute the inclusive oldest allowed posted_day (pull_day - max_age_days)."""
    target_tz = ZoneInfo(tz_name)
    if isinstance(now, datetime):
        ref = now if now.tzinfo is not None else now.replace(tzinfo=timezone.utc)
    elif isinstance(now, str) and now.strip():
        iso = now.strip()
        if iso.endswith("Z"):
            iso = iso[:-1] + "+00:00"
        parsed = datetime.fromisoformat(iso)
        ref = parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)
    else:
        ref = datetime.now(timezone.utc)

    pull_day = ref.astimezone(target_tz).date()
    return (pull_day - timedelta(days=max_age_days)).isoformat()


def resolve_stage6_policy(settings: dict[str, Any]) -> tuple[tuple[str, ...], bool]:
    """Resolve allowed Stage 6 tiers and whether UNCLEAR jobs enter drafting."""
    cfg = settings.get("stage6")
    if not isinstance(cfg, dict):
        return ("A", "B", "C"), True
    raw_tiers = cfg.get("tiers") or ("A", "B", "C")
    tiers = tuple(
        str(t).strip().upper()
        for t in raw_tiers
        if str(t).strip().upper() in ("A", "B", "C")
    ) or ("A", "B", "C")
    allow_unclear = bool(cfg.get("allowUnclear", True))
    return tiers, allow_unclear


def ensure_jobs_columns(conn: sqlite3.Connection) -> None:
    """Idempotently migrate jobs table to include indexed posted_day and backfill existing rows."""
    cols = {
        str(row["name"] if isinstance(row, sqlite3.Row) else row[1])
        for row in conn.execute("PRAGMA table_info(jobs)").fetchall()
    }
    if not cols:
        return
    if "posted_day" not in cols:
        with conn:
            conn.execute("ALTER TABLE jobs ADD COLUMN posted_day TEXT")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_jobs_posted_day ON jobs(posted_day DESC, first_seen_at ASC)"
    )
    stale_rows = conn.execute(
        """
        SELECT id, posted_at
        FROM jobs
        WHERE posted_at IS NOT NULL
          AND TRIM(posted_at) != ''
          AND (posted_day IS NULL OR posted_day = '')
        """
    ).fetchall()
    if stale_rows:
        updates: list[tuple[str | None, int]] = []
        for row in stale_rows:
            _norm, day = normalize_posted_at(row["posted_at"])
            if day:
                updates.append((day, int(row["id"])))
        if updates:
            with conn:
                conn.executemany(
                    "UPDATE jobs SET posted_day = ? WHERE id = ?",
                    updates,
                )


def expire_stale_jobs(
    conn: sqlite3.Connection,
    *,
    cutoff_day: str | None = None,
    now_iso: str | None = None,
    max_age_days: int = DEFAULT_FRESHNESS_DAYS,
    tz_name: str = DEFAULT_TIMEZONE,
) -> int:
    """Close open unexported jobs whose posted_day is strictly older than cutoff_day."""
    cutoff = cutoff_day or rolling_cutoff_day(now_iso, max_age_days=max_age_days, tz_name=tz_name)
    closed_ts = now_iso or datetime.now(timezone.utc).isoformat()
    with conn:
        cur = conn.execute(
            """
            UPDATE jobs
            SET closed_at = COALESCE(closed_at, ?)
            WHERE closed_at IS NULL
              AND posted_day IS NOT NULL
              AND posted_day != ''
              AND posted_day < ?
              AND NOT EXISTS (
                    SELECT 1
                    FROM outputs o
                    WHERE o.job_id = jobs.id
                      AND COALESCE(o.status, '') IN ('approved', 'rejected')
                  )
            """,
            (closed_ts, cutoff),
        )
        return int(cur.rowcount or 0)


def get_source_state(conn: sqlite3.Connection, source_id: str) -> dict[str, Any] | None:
    """Return persisted quota/discovery metadata for source_id if present."""
    row = conn.execute(
        """
        SELECT source_id, daily_date, daily_requests, discovered_at, payload_json
        FROM source_state
        WHERE source_id = ?
        """,
        (source_id,),
    ).fetchone()
    if row is None:
        return None
    payload: Any = None
    raw_json = str(row["payload_json"] or "")
    if raw_json:
        try:
            payload = json.loads(raw_json)
        except json.JSONDecodeError:
            payload = None
    return {
        "source_id": str(row["source_id"]),
        "daily_date": str(row["daily_date"] or ""),
        "daily_requests": int(row["daily_requests"] or 0),
        "discovered_at": row["discovered_at"],
        "payload": payload,
    }


def save_source_discovery_cache(
    conn: sqlite3.Connection,
    source_id: str,
    payload: Any,
    *,
    discovered_at: str | None = None,
) -> None:
    """Persist cached discovery output in source_state."""
    ts = discovered_at or datetime.now(timezone.utc).isoformat()
    raw_json = json.dumps(payload, ensure_ascii=False)
    with conn:
        conn.execute(
            """
            INSERT INTO source_state (source_id, daily_date, daily_requests, discovered_at, payload_json)
            VALUES (?, '', 0, ?, ?)
            ON CONFLICT(source_id) DO UPDATE SET
                discovered_at = excluded.discovered_at,
                payload_json = excluded.payload_json
            """,
            (source_id, ts, raw_json),
        )


def consume_daily_source_quota(
    conn: sqlite3.Connection,
    source_id: str,
    *,
    max_requests_per_day: int,
    day_str: str | None = None,
    tz_name: str = DEFAULT_TIMEZONE,
) -> bool:
    """Atomically check and increment per-day source request quota; returns True if allowed."""
    today = day_str or datetime.now(timezone.utc).astimezone(ZoneInfo(tz_name)).date().isoformat()
    with conn:
        row = conn.execute(
            "SELECT daily_date, daily_requests FROM source_state WHERE source_id = ?",
            (source_id,),
        ).fetchone()
        current_count = int(row["daily_requests"] or 0) if (row is not None and row["daily_date"] == today) else 0
        if current_count >= max_requests_per_day:
            return False
        new_count = current_count + 1
        conn.execute(
            """
            INSERT INTO source_state (source_id, daily_date, daily_requests)
            VALUES (?, ?, ?)
            ON CONFLICT(source_id) DO UPDATE SET
                daily_date = excluded.daily_date,
                daily_requests = CASE
                    WHEN source_state.daily_date = excluded.daily_date
                        THEN source_state.daily_requests + 1
                    ELSE 1
                END
            """,
            (source_id, today, new_count),
        )
    return True


_BOARD_CHECKPOINT_PREFIX: Final[str] = "board:"


def board_checkpoint_key(board_id: str) -> str:
    """Return canonical source_state key for Stage 0 per-board checkpoints."""
    return f"{_BOARD_CHECKPOINT_PREFIX}{board_id}"


def _parse_utc_timestamp(ts_text: str | None) -> datetime | None:
    """Parse an ISO-8601 timestamp into an aware UTC datetime, or None if invalid."""
    if not ts_text:
        return None
    raw = str(ts_text).strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def get_board_last_ingested_map(conn: sqlite3.Connection) -> dict[str, str]:
    """Return {board_id: last_ingested_iso} for boards previously checkpointed in Stage 0."""
    rows = conn.execute(
        """
        SELECT source_id, discovered_at
        FROM source_state
        WHERE source_id LIKE ?
          AND discovered_at IS NOT NULL
          AND discovered_at != ''
        """,
        (f"{_BOARD_CHECKPOINT_PREFIX}%",),
    ).fetchall()
    prefix_len = len(_BOARD_CHECKPOINT_PREFIX)
    return {
        str(row["source_id"])[prefix_len:]: str(row["discovered_at"])
        for row in rows
    }


def is_board_within_cooldown(
    last_ingested_at: str | None,
    *,
    now_iso: str | None = None,
    cooldown_minutes: float = 0.0,
) -> bool:
    """Return True if last_ingested_at is strictly younger than cooldown_minutes."""
    if cooldown_minutes <= 0 or not last_ingested_at:
        return False
    last_dt = _parse_utc_timestamp(last_ingested_at)
    if last_dt is None:
        return False
    now_dt = _parse_utc_timestamp(now_iso) if now_iso else datetime.now(timezone.utc)
    if now_dt is None:
        now_dt = datetime.now(timezone.utc)
    age_seconds = (now_dt - last_dt).total_seconds()
    return 0.0 <= age_seconds < (float(cooldown_minutes) * 60.0)


def mark_board_ingested(
    conn: sqlite3.Connection,
    board_id: str,
    *,
    ingested_at: str | None = None,
    meta: dict[str, Any] | None = None,
) -> None:
    """Persist per-board Stage 0 completion checkpoint in source_state."""
    ts = ingested_at or datetime.now(timezone.utc).isoformat()
    save_source_discovery_cache(
        conn,
        board_checkpoint_key(board_id),
        meta or {},
        discovered_at=ts,
    )


def ensure_outputs_columns(conn: sqlite3.Connection) -> None:
    """Idempotently migrate pre-Phase-10 outputs table to include status and approved_at."""
    cols = {
        str(row["name"] if isinstance(row, sqlite3.Row) else row[1])
        for row in conn.execute("PRAGMA table_info(outputs)").fetchall()
    }
    if not cols:
        return
    statements: list[str] = []
    if "status" not in cols:
        statements.append("ALTER TABLE outputs ADD COLUMN status TEXT")
    if "approved_at" not in cols:
        statements.append("ALTER TABLE outputs ADD COLUMN approved_at TEXT")
    if statements:
        with conn:
            for stmt in statements:
                conn.execute(stmt)


def init_schema(conn: sqlite3.Connection) -> None:
    """Create all Section 6 tables/indexes and seed single-row state tables."""
    conn.executescript(SCHEMA_SQL)
    ensure_jobs_columns(conn)
    ensure_outputs_columns(conn)
    with conn:
        conn.execute(
            "INSERT OR IGNORE INTO api_rate_state (id, next_allowed_at) VALUES (1, 0.0)"
        )
        conn.execute(
            "INSERT OR IGNORE INTO facts_meta (id, facts_version, facts_blob_hash) "
            "VALUES (1, 0, '')"
        )


def release_file_page_cache(path: str | os.PathLike[str]) -> None:
    """Hint the OS kernel to drop cached file pages after one-off reads or writes."""
    posix_fadvise = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if posix_fadvise is None or dontneed is None:
        return
    try:
        fd = os.open(os.fspath(path), os.O_RDONLY)
    except OSError:
        return
    try:
        posix_fadvise(fd, 0, 0, dontneed)
    except OSError:
        pass
    finally:
        os.close(fd)


def _safe_stat_sig(path: Path) -> tuple[int, int, int] | None:
    try:
        st = path.stat()
        return (st.st_ino, st.st_size, st.st_mtime_ns)
    except OSError:
        return None


def _safe_read_slice(path: Path, offset: int, length: int) -> bytes:
    try:
        with open(path, "rb") as fh:
            fh.seek(offset)
            return fh.read(length)
    except OSError:
        return b""


def _safe_wal_sig(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    if st.st_size <= 0:
        return None
    return (st.st_size, st.st_mtime_ns)


def sqlite_state_fingerprint(db_path: str | os.PathLike[str]) -> tuple[object, ...]:
    """Return a cheap, high-resolution state signature for a SQLite DB and WAL/SHM."""
    target = Path(db_path)
    wal_sig = _safe_wal_sig(Path(f"{target}-wal"))
    return (
        _safe_stat_sig(target),
        _safe_read_slice(target, 24, 4),
        wal_sig,
        _safe_read_slice(Path(f"{target}-shm"), 0, 48) if wal_sig is not None else b"",
        _safe_stat_sig(Path(f"{target}-journal")),
    )


def backup_ledger(
    conn: sqlite3.Connection,
    backup_path: str | os.PathLike[str] | None = None,
) -> Path:
    """Atomically snapshot the live WAL database to a plain file via sqlite3.backup()."""
    target = Path(backup_path) if backup_path is not None else DEFAULT_BACKUP_PATH
    target.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.",
        suffix=".tmp",
        dir=str(target.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)

    try:
        dst_conn = sqlite3.connect(str(tmp_path))
        try:
            conn.backup(dst_conn)
            dst_conn.commit()
        finally:
            dst_conn.close()
        os.replace(tmp_path, target)
        release_file_page_cache(target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    return target


def init_ledger(
    db_path: str | os.PathLike[str] | None = None,
    backup_path: str | os.PathLike[str] | None = None,
) -> dict[str, object]:
    """Initialize the ledger database, seed required single-row tables, and back up."""
    version_tuple = assert_sqlite_version()
    conn = connect(db_path=db_path)
    try:
        init_schema(conn)
        journal_mode = str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()
        tables = [
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' "
                "ORDER BY name"
            ).fetchall()
        ]
        rate_row = conn.execute(
            "SELECT id, next_allowed_at FROM api_rate_state WHERE id = 1"
        ).fetchone()
        written_backup = backup_ledger(conn, backup_path=backup_path)
    finally:
        conn.close()

    return {
        "db_path": str(Path(db_path) if db_path is not None else DEFAULT_DB_PATH),
        "backup_path": str(written_backup),
        "sqlite_version": sqlite3.sqlite_version,
        "sqlite_version_tuple": list(version_tuple),
        "journal_mode": journal_mode,
        "tables": tables,
        "api_rate_state": dict(rate_row) if rate_row is not None else None,
    }
