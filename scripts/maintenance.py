"""Weekly SQLite ledger maintenance, WAL truncation, temp bundle cleanup, and atomic backup."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final, Sequence

if __package__:
    from .common.ledger import (
        DEFAULT_BACKUP_PATH,
        DEFAULT_DB_PATH,
        backup_ledger,
        connect,
        init_schema,
    )
    from .export_bundle import DEFAULT_OUT_DIR
else:
    _SCRIPTS_DIR = Path(__file__).resolve().parent
    if str(_SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS_DIR))

    from common.ledger import (
        DEFAULT_BACKUP_PATH,
        DEFAULT_DB_PATH,
        backup_ledger,
        connect,
        init_schema,
    )
    from export_bundle import DEFAULT_OUT_DIR

logger = logging.getLogger(__name__)

STAGING_DIR_PREFIXES: Final[tuple[str, ...]] = (".tmp_", ".old_")
DEFAULT_STALE_HOURS: Final[float] = 24.0


def clean_stale_staging_dirs(
    out_dir: Path,
    *,
    stale_hours: float = DEFAULT_STALE_HOURS,
    now_ts: float | None = None,
) -> tuple[list[str], list[str]]:
    """Remove orphaned .tmp_* / .old_* staging folders older than stale_hours from out_dir."""
    if not out_dir.exists():
        return [], []

    ref_ts = now_ts if now_ts is not None else time.time()
    cutoff_ts = ref_ts - max(0.0, stale_hours) * 3600.0
    removed: list[str] = []
    kept: list[str] = []

    scan_roots = [out_dir] + [
        sub
        for sub in sorted(out_dir.iterdir(), key=lambda p: p.name)
        if sub.is_dir() and sub.name.startswith("Tier_")
    ]
    for root in scan_roots:
        for entry in sorted(root.iterdir(), key=lambda p: p.name):
            if not entry.is_dir():
                continue
            if not entry.name.startswith(STAGING_DIR_PREFIXES):
                continue
            rel_name = entry.name if root == out_dir else f"{root.name}/{entry.name}"
            mtime = entry.stat().st_mtime
            if stale_hours <= 0.0 or mtime <= cutoff_ts:
                shutil.rmtree(entry, ignore_errors=False)
                removed.append(rel_name)
            else:
                kept.append(rel_name)

    return removed, kept


def run_maintenance(
    *,
    db_path: Path = DEFAULT_DB_PATH,
    backup_path: Path | None = DEFAULT_BACKUP_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
    stale_hours: float = DEFAULT_STALE_HOURS,
) -> dict[str, Any]:
    """Run WAL checkpoint (TRUNCATE), integrity_check, staging cleanup, and atomic backup."""
    ran_at = datetime.now(timezone.utc).replace(microsecond=0).isoformat()

    conn = connect(db_path=db_path)
    try:
        init_schema(conn)
        chk_row = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        wal_checkpoint = {
            "busy": int(chk_row[0]) if chk_row is not None else -1,
            "log_frames": int(chk_row[1]) if chk_row is not None else -1,
            "checkpointed_frames": int(chk_row[2]) if chk_row is not None else -1,
        }

        integrity_rows = [
            str(r[0]) for r in conn.execute("PRAGMA integrity_check").fetchall()
        ]
        integrity_ok = integrity_rows == ["ok"]
        if not integrity_ok:
            raise RuntimeError(f"SQLite integrity_check failed: {integrity_rows}")

        removed_dirs, kept_dirs = clean_stale_staging_dirs(
            out_dir, stale_hours=stale_hours
        )

        backed_up_to: str | None = None
        if backup_path is not None:
            dest = backup_ledger(conn, backup_path=backup_path)
            backed_up_to = str(dest)

        return {
            "ok": True,
            "ran_at": ran_at,
            "db_path": str(db_path),
            "wal_checkpoint": wal_checkpoint,
            "integrity_check": integrity_rows[0],
            "removed_temp_dirs": removed_dirs,
            "kept_temp_dirs": kept_dirs,
            "backup_path": backed_up_to,
        }
    finally:
        conn.close()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run ZYREN JobPilot weekly ledger maintenance and cleanup."
    )
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--backup-path", type=Path, default=DEFAULT_BACKUP_PATH)
    parser.add_argument("--no-backup", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--stale-hours", type=float, default=DEFAULT_STALE_HOURS)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    args = _parse_args(argv)
    backup_target: Path | None = None if args.no_backup else args.backup_path
    report = run_maintenance(
        db_path=args.db_path,
        backup_path=backup_target,
        out_dir=args.out_dir,
        stale_hours=args.stale_hours,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
