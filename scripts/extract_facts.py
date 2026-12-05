"""Read-only CV parser and idempotent atomic fact extractor -> data/facts.json + SQLite."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import sqlite3
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Final

import docx
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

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
from common.textnorm import normalize_text, normalized_hash, scrub_contact_pii

DEFAULT_CV_PATH: Final[Path] = Path("/workspace/data/cv_source.docx")
DEFAULT_FACTS_PATH: Final[Path] = Path("/workspace/data/facts.json")

_FACT_ID_RE: Final[re.Pattern[str]] = re.compile(r"^FACT-(\d+)$")

_SECTION_ALIASES: Final[dict[str, str]] = {
    "persönliche daten": "personal",
    "personal data": "personal",
    "personal details": "personal",
    "akademische ausbildung": "education",
    "education": "education",
    "ausbildung": "education",
    "weiterbildung & selbststudium": "further_study",
    "weiterbildung und selbststudium": "further_study",
    "projects": "further_study",
    "berufserfahrung": "experience",
    "work experience": "experience",
    "experience": "experience",
    "ehrenamtliches engagement": "volunteering",
    "volunteering": "volunteering",
    "it-kenntnisse und sprachen": "skills",
    "skills & languages": "skills",
    "skills": "skills",
}

_PII_ROW_PREFIXES: Final[tuple[str, ...]] = (
    "name:",
    "anschrift:",
    "adresse:",
    "address:",
    "telefon",
    "tel:",
    "phone:",
    "whatsapp",
    "email:",
    "e-mail:",
    "geburtsdatum",
    "date of birth",
    "dob:",
)


@dataclass(frozen=True, slots=True)
class ExtractedFact:
    """Atomic, single-claim fact parsed from the CV prior to ID assignment."""

    text: str
    source: str
    role_id: str


def file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file opened strictly read-only."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _dedup_row_cells(row) -> list[list[str]]:
    """Return deduplicated cells in a Word table row, each as non-empty lines."""
    seen_tc: set[int] = set()
    cells_lines: list[list[str]] = []
    for cell in row.cells:
        tc_id = id(cell._tc)
        if tc_id in seen_tc:
            continue
        seen_tc.add(tc_id)
        lines = [normalize_text(p.text) for p in cell.paragraphs]
        lines = [ln for ln in lines if ln]
        if lines:
            cells_lines.append(lines)
    return cells_lines


def _split_outside_parens(text: str, sep: str = ",") -> list[str]:
    """Split a delimited skill list without breaking parenthetical expressions."""
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")" and depth > 0:
            depth -= 1
        if ch == sep and depth == 0:
            item = normalize_text("".join(buf))
            if item:
                parts.append(item)
            buf.clear()
        else:
            buf.append(ch)
    tail = normalize_text("".join(buf))
    if tail:
        parts.append(tail)
    return parts


def _clean_pipe_parts(raw: str) -> list[str]:
    return [normalize_text(p) for p in raw.split("|") if normalize_text(p)]


def _parse_personal_table(table: Table) -> list[ExtractedFact]:
    """Extract only non-PII public profile / status items from personal table."""
    facts: list[ExtractedFact] = []
    for row in table.rows:
        cells = _dedup_row_cells(row)
        if not cells:
            continue
        joined = normalize_text(" ".join(" ".join(c) for c in cells))
        low = joined.lower()
        if any(low.startswith(prefix) for prefix in _PII_ROW_PREFIXES):
            continue

        if low.startswith("staatsangehörigkeit:") or low.startswith("nationality:"):
            facts.append(
                ExtractedFact(
                    text=scrub_contact_pii(joined),
                    source="cv_source.docx:personal",
                    role_id="personal",
                )
            )
            continue

        for cell_lines in cells:
            for ln in cell_lines:
                for item in _clean_pipe_parts(re.sub(r"(?i)^profile:\s*", "", ln)):
                    if item.lower().startswith("github:"):
                        facts.append(
                            ExtractedFact(
                                text=scrub_contact_pii(item),
                                source="cv_source.docx:personal",
                                role_id="personal",
                            )
                        )
    return facts


def _parse_education_table(table: Table) -> list[ExtractedFact]:
    """Decompose academic education entries into atomic, context-anchored claims."""
    facts: list[ExtractedFact] = []
    for idx, row in enumerate(table.rows, start=1):
        cells = _dedup_row_cells(row)
        if len(cells) < 2:
            continue
        period = normalize_text(" ".join(cells[0]))
        lines = cells[1]
        role_id = f"edu-{idx}"
        source = f"cv_source.docx:education:{role_id}"

        title = lines[0] if lines else ""
        institution = ""
        rest: list[str] = []
        for ln in lines[1:]:
            low = ln.lower()
            if low.startswith("institution:") or low.startswith("schule:"):
                institution = normalize_text(ln.split(":", 1)[1])
            else:
                rest.append(ln)

        anchor = f"{period}: {title}"
        if institution:
            anchor = f"{anchor} ({institution})"
        facts.append(ExtractedFact(text=scrub_contact_pii(anchor), source=source, role_id=role_id))

        for detail in rest:
            facts.append(
                ExtractedFact(
                    text=scrub_contact_pii(f"{title} ({period}): {detail}"),
                    source=source,
                    role_id=role_id,
                )
            )
    return facts


def _parse_timeline_table(
    table: Table, section_key: str, role_prefix: str
) -> list[ExtractedFact]:
    """Decompose timeline roles (experience, volunteering, self-study/projects)."""
    facts: list[ExtractedFact] = []
    for idx, row in enumerate(table.rows, start=1):
        cells = _dedup_row_cells(row)
        if len(cells) < 2:
            continue
        period = normalize_text(" ".join(cells[0]))
        lines = cells[1]
        role_id = f"{role_prefix}-{idx}"
        source = f"cv_source.docx:{section_key}:{role_id}"

        header_parts: list[str] = []
        detail_lines: list[str] = []
        for li, ln in enumerate(lines):
            if li == 0:
                header_parts.extend(_clean_pipe_parts(ln))
            elif ln.startswith("|"):
                header_parts.extend(_clean_pipe_parts(ln))
            else:
                detail_lines.append(ln)

        role_title = header_parts[0] if header_parts else ""
        role_tags = header_parts[1:]
        header_desc = role_title
        if role_tags:
            header_desc = f"{role_title} ({', '.join(role_tags)})"

        if header_desc:
            facts.append(
                ExtractedFact(
                    text=scrub_contact_pii(f"{period}: {header_desc}"),
                    source=source,
                    role_id=role_id,
                )
            )

        for detail in detail_lines:
            facts.append(
                ExtractedFact(
                    text=scrub_contact_pii(f"{period} ({role_title}): {detail}"),
                    source=source,
                    role_id=role_id,
                )
            )
    return facts


def _parse_skills_table(table: Table) -> list[ExtractedFact]:
    """Decompose skill categories and language proficiencies into atomic single claims."""
    facts: list[ExtractedFact] = []
    for idx, row in enumerate(table.rows, start=1):
        cells = _dedup_row_cells(row)
        if len(cells) < 2:
            continue
        category = normalize_text(" ".join(cells[0])).rstrip(":")
        role_id = f"skill-{idx}"
        source = f"cv_source.docx:skills:{role_id}"

        for ln in cells[1]:
            low_cat = category.lower()
            is_natural_lang = (
                "sprachkenntnisse" in low_cat
                or low_cat in ("sprachen", "languages")
                or "spoken language" in low_cat
                or "foreign language" in low_cat
            )
            if is_natural_lang:
                items = _clean_pipe_parts(ln)
            else:
                items = _split_outside_parens(ln, ",")
            for item in items:
                facts.append(
                    ExtractedFact(
                        text=scrub_contact_pii(f"{category}: {item}"),
                        source=source,
                        role_id=role_id,
                    )
                )
    return facts


def parse_cv_docx(cv_path: Path) -> tuple[str, list[ExtractedFact]]:
    """Read cv_source.docx strictly read-only and extract atomic single-claim facts."""
    if not cv_path.is_file():
        raise FileNotFoundError(f"CV file not found: {cv_path}")

    with open(cv_path, "rb") as f:
        raw_bytes = f.read()
    cv_hash_before = hashlib.sha256(raw_bytes).hexdigest()

    doc = docx.Document(io.BytesIO(raw_bytes))

    current_section = "general"
    extracted: list[ExtractedFact] = []
    seen_hashes: set[str] = set()
    general_idx = 0

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            text = normalize_text(para.text)
            if not text:
                continue
            style_name = (para.style.name or "").strip().lower() if para.style else ""
            if style_name == "footer":
                continue
            sec = _SECTION_ALIASES.get(text.lower())
            if sec is not None:
                current_section = sec
                continue
            if current_section != "personal":
                general_idx += 1
                cleaned = scrub_contact_pii(text)
                if cleaned:
                    extracted.append(
                        ExtractedFact(
                            text=cleaned,
                            source=f"cv_source.docx:{current_section}",
                            role_id=f"{current_section}-p{general_idx}",
                        )
                    )
        elif isinstance(child, CT_Tbl):
            tbl = Table(child, doc)
            if current_section == "personal":
                batch = _parse_personal_table(tbl)
            elif current_section == "education":
                batch = _parse_education_table(tbl)
            elif current_section == "further_study":
                batch = _parse_timeline_table(tbl, "further_study", "study")
            elif current_section == "experience":
                batch = _parse_timeline_table(tbl, "experience", "exp")
            elif current_section == "volunteering":
                batch = _parse_timeline_table(tbl, "volunteering", "vol")
            elif current_section == "skills":
                batch = _parse_skills_table(tbl)
            else:
                batch = _parse_timeline_table(tbl, current_section, current_section)
            extracted.extend(batch)

    deduped: list[ExtractedFact] = []
    for fact in extracted:
        if not fact.text:
            continue
        h = normalized_hash(fact.text)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        deduped.append(fact)

    cv_hash_after = file_sha256(cv_path)
    if cv_hash_after != cv_hash_before:
        raise RuntimeError(
            f"CV immutability violation: {cv_path} hash changed during parse!"
        )

    return cv_hash_after, deduped


def _compute_facts_blob_hash(facts_records: list[dict[str, object]]) -> str:
    canonical = json.dumps(
        [
            {
                "id": r["id"],
                "text": r["text"],
                "confirmed": bool(r["confirmed"]),
                "source": r["source"],
                "role_id": r["role_id"],
            }
            for r in facts_records
        ],
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _load_existing_facts(
    conn: sqlite3.Connection, facts_path: Path
) -> dict[str, dict[str, object]]:
    """Load existing facts keyed by content_hash from SQLite (or facts.json fallback)."""
    by_hash: dict[str, dict[str, object]] = {}
    rows = conn.execute(
        "SELECT id, text, confirmed, source, role_id, content_hash FROM facts"
    ).fetchall()
    for row in rows:
        ch = row["content_hash"] or normalized_hash(row["text"])
        by_hash[ch] = {
            "id": row["id"],
            "text": row["text"],
            "confirmed": bool(row["confirmed"]),
            "source": row["source"],
            "role_id": row["role_id"],
            "content_hash": ch,
        }

    if not by_hash and facts_path.is_file():
        payload = json.loads(facts_path.read_text(encoding="utf-8"))
        items = payload["facts"] if isinstance(payload, dict) else payload
        for item in items:
            ch = normalized_hash(item["text"])
            by_hash[ch] = {
                "id": item["id"],
                "text": item["text"],
                "confirmed": bool(item.get("confirmed", False)),
                "source": item.get("source", ""),
                "role_id": item.get("role_id"),
                "content_hash": ch,
            }

    return by_hash


def _max_fact_number(existing_records: dict[str, dict[str, object]]) -> int:
    max_num = 0
    for rec in existing_records.values():
        m = _FACT_ID_RE.match(str(rec["id"]))
        if m:
            max_num = max(max_num, int(m.group(1)))
    return max_num


def _atomic_write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
            f.write("\n")
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _sync_records_to_db_and_json(
    conn: sqlite3.Connection,
    records: list[dict[str, object]],
    *,
    cv_sha256: str,
    facts_path: Path,
    backup_path: Path,
) -> tuple[int, str, bool]:
    """Persist facts into SQLite + facts.json, incrementing facts_version only on diff."""
    now_iso = datetime.now(timezone.utc).isoformat()
    new_blob_hash = _compute_facts_blob_hash(records)

    meta = conn.execute(
        "SELECT facts_version, facts_blob_hash FROM facts_meta WHERE id = 1"
    ).fetchone()
    prev_version = int(meta["facts_version"]) if meta is not None else 0
    prev_hash = str(meta["facts_blob_hash"]) if meta is not None else ""

    changed = new_blob_hash != prev_hash
    new_version = prev_version + 1 if changed else prev_version

    if changed:
        with conn:
            conn.execute("DELETE FROM facts")
            conn.executemany(
                """
                INSERT INTO facts (id, text, confirmed, source, role_id, content_hash, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        r["id"],
                        r["text"],
                        1 if r["confirmed"] else 0,
                        r["source"],
                        r["role_id"],
                        r["content_hash"],
                        now_iso,
                    )
                    for r in records
                ],
            )
            conn.execute(
                """
                UPDATE facts_meta
                SET facts_version = ?,
                    facts_blob_hash = ?,
                    embed_model = NULL,
                    embed_dimensions = NULL,
                    embed_vec = NULL,
                    updated_at = ?
                WHERE id = 1
                """,
                (new_version, new_blob_hash, now_iso),
            )
        backup_ledger(conn, backup_path=backup_path)

    payload = {
        "facts_version": new_version,
        "facts_blob_hash": new_blob_hash,
        "cv_sha256": cv_sha256,
        "facts": [
            {
                "id": r["id"],
                "text": r["text"],
                "confirmed": bool(r["confirmed"]),
                "source": r["source"],
                "role_id": r["role_id"],
            }
            for r in records
        ],
    }

    if changed or not facts_path.is_file():
        _atomic_write_json(facts_path, payload)

    return new_version, new_blob_hash, changed


def extract_and_sync(
    *,
    cv_path: Path = DEFAULT_CV_PATH,
    facts_path: Path = DEFAULT_FACTS_PATH,
    db_path: Path = DEFAULT_DB_PATH,
    backup_path: Path = DEFAULT_BACKUP_PATH,
) -> dict[str, object]:
    """Parse CV read-only and idempotently sync atomic facts to facts.json and SQLite."""
    cv_sha256, extracted = parse_cv_docx(cv_path)

    conn = connect(db_path=db_path)
    try:
        init_schema(conn)
        existing_by_hash = _load_existing_facts(conn, facts_path)
        next_num = _max_fact_number(existing_by_hash) + 1

        records: list[dict[str, object]] = []
        matched = 0
        added = 0
        for item in extracted:
            ch = normalized_hash(item.text)
            prev = existing_by_hash.get(ch)
            if prev is not None:
                fact_id = str(prev["id"])
                confirmed = bool(prev["confirmed"])
                matched += 1
            else:
                fact_id = f"FACT-{next_num}"
                next_num += 1
                confirmed = False
                added += 1

            records.append(
                {
                    "id": fact_id,
                    "text": item.text,
                    "confirmed": confirmed,
                    "source": item.source,
                    "role_id": item.role_id,
                    "content_hash": ch,
                }
            )

        version, blob_hash, changed = _sync_records_to_db_and_json(
            conn,
            records,
            cv_sha256=cv_sha256,
            facts_path=facts_path,
            backup_path=backup_path,
        )
    finally:
        conn.close()

    return {
        "cv_path": str(cv_path),
        "cv_sha256": cv_sha256,
        "facts_path": str(facts_path),
        "facts_version": version,
        "facts_blob_hash": blob_hash,
        "changed": changed,
        "total_facts": len(records),
        "matched_existing": matched,
        "added_new": added,
        "confirmed_count": sum(1 for r in records if r["confirmed"]),
        "facts": records,
    }


def _parse_id_list(raw: str) -> set[str]:
    return {part.strip().upper() for part in raw.split(",") if part.strip()}


def apply_confirmation(
    *,
    confirm_spec: str | None,
    exclude_spec: str | None,
    cv_path: Path = DEFAULT_CV_PATH,
    facts_path: Path = DEFAULT_FACTS_PATH,
    db_path: Path = DEFAULT_DB_PATH,
    backup_path: Path = DEFAULT_BACKUP_PATH,
) -> dict[str, object]:
    """Update human confirmation flags on extracted facts in SQLite and facts.json."""
    cv_sha256 = file_sha256(cv_path) if cv_path.is_file() else ""

    conn = connect(db_path=db_path)
    try:
        init_schema(conn)
        rows = conn.execute(
            "SELECT id, text, confirmed, source, role_id, content_hash FROM facts ORDER BY rowid"
        ).fetchall()
        if not rows:
            raise RuntimeError(
                "No facts found in SQLite; run extract_facts.py first before --confirm/--exclude"
            )

        records = [
            {
                "id": str(r["id"]),
                "text": str(r["text"]),
                "confirmed": bool(r["confirmed"]),
                "source": str(r["source"]),
                "role_id": r["role_id"],
                "content_hash": str(r["content_hash"] or normalized_hash(str(r["text"]))),
            }
            for r in rows
        ]
        valid_ids = {r["id"] for r in records}

        exclude_ids = _parse_id_list(exclude_spec) if exclude_spec else set()
        unknown_excl = exclude_ids - valid_ids
        if unknown_excl:
            raise ValueError(f"Unknown fact IDs in --exclude: {sorted(unknown_excl)}")

        if confirm_spec is not None:
            if confirm_spec.strip().lower() == "all":
                for r in records:
                    r["confirmed"] = r["id"] not in exclude_ids
            else:
                confirm_ids = _parse_id_list(confirm_spec)
                unknown_conf = confirm_ids - valid_ids
                if unknown_conf:
                    raise ValueError(
                        f"Unknown fact IDs in --confirm: {sorted(unknown_conf)}"
                    )
                overlap = confirm_ids & exclude_ids
                if overlap:
                    raise ValueError(
                        f"Fact IDs listed in both --confirm and --exclude: {sorted(overlap)}"
                    )
                for r in records:
                    if r["id"] in confirm_ids:
                        r["confirmed"] = True
                    elif r["id"] in exclude_ids:
                        r["confirmed"] = False
        elif exclude_ids:
            for r in records:
                if r["id"] in exclude_ids:
                    r["confirmed"] = False

        version, blob_hash, changed = _sync_records_to_db_and_json(
            conn,
            records,
            cv_sha256=cv_sha256,
            facts_path=facts_path,
            backup_path=backup_path,
        )
    finally:
        conn.close()

    return {
        "cv_sha256": cv_sha256,
        "facts_path": str(facts_path),
        "facts_version": version,
        "facts_blob_hash": blob_hash,
        "changed": changed,
        "total_facts": len(records),
        "confirmed_count": sum(1 for r in records if r["confirmed"]),
        "facts": records,
    }


def build_parser() -> argparse.ArgumentParser:
    """Construct CLI parser for extract_facts.py."""
    parser = argparse.ArgumentParser(
        description="Parse immutable cv_source.docx into atomic facts and sync facts.json + SQLite."
    )
    parser.add_argument(
        "--confirm",
        type=str,
        default=None,
        help="Confirm facts: 'all' or comma-separated IDs (e.g. FACT-1,FACT-2).",
    )
    parser.add_argument(
        "--exclude",
        type=str,
        default=None,
        help="Exclude/unconfirm comma-separated IDs (e.g. FACT-3,FACT-7).",
    )
    parser.add_argument("--cv-path", type=Path, default=DEFAULT_CV_PATH)
    parser.add_argument("--facts-path", type=Path, default=DEFAULT_FACTS_PATH)
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--backup-path", type=Path, default=DEFAULT_BACKUP_PATH)
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output full JSON summary instead of human-readable table.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entrypoint for fact extraction and confirmation."""
    args = build_parser().parse_args(argv)

    if args.confirm is not None or args.exclude is not None:
        result = apply_confirmation(
            confirm_spec=args.confirm,
            exclude_spec=args.exclude,
            cv_path=args.cv_path,
            facts_path=args.facts_path,
            db_path=args.db_path,
            backup_path=args.backup_path,
        )
    else:
        result = extract_and_sync(
            cv_path=args.cv_path,
            facts_path=args.facts_path,
            db_path=args.db_path,
            backup_path=args.backup_path,
        )

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    print(
        f"facts_version={result['facts_version']} "
        f"changed={result['changed']} "
        f"total={result['total_facts']} "
        f"confirmed={result['confirmed_count']} "
        f"cv_sha256={result['cv_sha256']}"
    )
    print(f"facts_blob_hash={result['facts_blob_hash']}")
    for r in result["facts"]:
        status = "CONFIRMED" if r["confirmed"] else "UNCONFIRMED"
        print(f"{r['id']} [{status}] ({r['role_id']}): {r['text']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
