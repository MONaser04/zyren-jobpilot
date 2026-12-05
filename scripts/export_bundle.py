"""Stage 6 atomic cover letter DOCX renderer, 1-page verifier, and 4-artifact exporter."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unicodedata
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Final, Sequence

from docx import Document
from docx.oxml.ns import qn

if __package__:
    from .check_letter import (
        ALL_BODY_SLOTS,
        DEFAULT_FACTS_JSON,
        DEFAULT_TEMPLATE_MD,
        MAX_BODY_WORDS,
        MAX_PAGES,
        MAX_TOTAL_CHARS,
        REQUIRED_PLACEHOLDERS,
        TemplateSpec,
        load_facts_map,
        load_template_spec,
        strip_fact_tags,
        validate_draft,
    )
    from .common.filters import is_valid_through_expired
    from .common.ledger import (
        DEFAULT_BACKUP_PATH,
        DEFAULT_DB_PATH,
        DEFAULT_FRESHNESS_DAYS,
        DEFAULT_TIMEZONE,
        backup_ledger,
        connect,
        normalize_posted_at,
        release_file_page_cache,
        rolling_cutoff_day,
    )
    from .common.textnorm import normalize_text
    from .critic_letter import CriticAuditResult, CritiqueWorkflowResult, _load_saved_draft
    from .draft_letter import CHECK_THIS_FLAG, DraftLetterResult
    from .score_jobs import load_confirmed_facts, utc_now_iso
else:
    _SCRIPTS_DIR = Path(__file__).resolve().parent
    if str(_SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS_DIR))

    from check_letter import (
        ALL_BODY_SLOTS,
        DEFAULT_FACTS_JSON,
        DEFAULT_TEMPLATE_MD,
        MAX_BODY_WORDS,
        MAX_PAGES,
        MAX_TOTAL_CHARS,
        REQUIRED_PLACEHOLDERS,
        TemplateSpec,
        load_facts_map,
        load_template_spec,
        strip_fact_tags,
        validate_draft,
    )
    from common.filters import is_valid_through_expired
    from common.ledger import (
        DEFAULT_BACKUP_PATH,
        DEFAULT_DB_PATH,
        DEFAULT_FRESHNESS_DAYS,
        DEFAULT_TIMEZONE,
        backup_ledger,
        connect,
        normalize_posted_at,
        release_file_page_cache,
        rolling_cutoff_day,
    )
    from common.textnorm import normalize_text
    from critic_letter import CriticAuditResult, CritiqueWorkflowResult, _load_saved_draft
    from draft_letter import CHECK_THIS_FLAG, DraftLetterResult
    from score_jobs import load_confirmed_facts, utc_now_iso

logger = logging.getLogger(__name__)

DEFAULT_TEMPLATE_DOCX: Final[Path] = Path("/workspace/template/cover_letter_template.docx")
DEFAULT_OUT_DIR: Final[Path] = Path("/workspace/out")
DEFAULT_SETTINGS_PATH: Final[Path] = Path("/workspace/config/settings.json")

SIGNATURE_MEDIA_CANDIDATES: Final[tuple[str, ...]] = (
    "word/media/image1.jpeg",
    "word/media/image1.jpg",
    "word/media/image1.png",
)

_UNRESOLVED_MARKER_RE: Final[re.Pattern[str]] = re.compile(
    r"\{\{[^}]*\}\}|\[\[[^\]]*\]\]|\[FACT-\d+\]",
    flags=re.IGNORECASE,
)

# Exact German->English fixed boilerplate swaps in cover_letter_template.docx
# matching template/cover-letter.template.md. Applied BEFORE {{slot}} expansion.
EN_FIXED_ANCHOR_REPLACEMENTS: Final[tuple[tuple[str, str], ...]] = (
    ("Bewerbung als ", "Application for "),
    ("Mit freundlichen Grüßen", "Sincerely,"),
    ("Anlagen", "Attachments"),
)


@dataclass(slots=True)
class ExportBundleResult:
    """Result of pre-export guards, DOCX rendering, 1-page check, and atomic export."""

    exported: bool
    export_blocked: bool
    block_reasons: list[str]
    bundle_dir: Path | None
    docx_path: Path | None
    job_txt_path: Path | None
    gaps_md_path: Path | None
    check_report_path: Path | None
    template_sha256: str | None
    docx_verification: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "exported": self.exported,
            "export_blocked": self.export_blocked,
            "block_reasons": list(self.block_reasons),
            "bundle_dir": str(self.bundle_dir) if self.bundle_dir else None,
            "docx_path": str(self.docx_path) if self.docx_path else None,
            "job_txt_path": str(self.job_txt_path) if self.job_txt_path else None,
            "gaps_md_path": str(self.gaps_md_path) if self.gaps_md_path else None,
            "check_report_path": str(self.check_report_path) if self.check_report_path else None,
            "template_sha256": self.template_sha256,
            "docx_verification": self.docx_verification,
        }


_SHA256_CACHE_MAX_ENTRIES: Final[int] = 16
_SHA256_CACHE: dict[tuple[str, int, int, int, int], str] = {}
_TEMPLATE_BYTES_CACHE_MAX_ENTRIES: Final[int] = 4
_TEMPLATE_BYTES_CACHE_MAX_FILE_BYTES: Final[int] = 512 * 1024
_TEMPLATE_BYTES_CACHE: dict[tuple[str, int, int, int, int], tuple[str, bytes]] = {}
_SHA256_CACHE_LOCK = threading.Lock()


def clear_sha256_cache() -> None:
    """Clear bounded in-process file SHA-256 and template-bytes metadata caches."""
    with _SHA256_CACHE_LOCK:
        _SHA256_CACHE.clear()
        _TEMPLATE_BYTES_CACHE.clear()


def _store_bounded_entry(
    cache: dict[tuple[str, int, int, int, int], Any],
    key: tuple[str, int, int, int, int],
    value: Any,
    max_entries: int,
) -> None:
    if key not in cache:
        while len(cache) >= max_entries:
            oldest_key = next(iter(cache))
            del cache[oldest_key]
    cache[key] = value


def _read_resilient(
    resolved: Path,
    consumer_factory: Any,
    *,
    chunk_size: int = 16384,
) -> Any:
    """Read a file in bounded chunks with GC/backoff retries on transient WSL2 9p ENOMEM."""
    import errno
    import gc
    import time

    attempt_chunks = (chunk_size, max(4096, chunk_size // 2), 4096, 4096)
    delays = (0.05, 0.15, 0.35)
    for attempt_idx, cur_chunk in enumerate(attempt_chunks):
        consume, finish = consumer_factory()
        try:
            with resolved.open("rb") as fh:
                while True:
                    block = fh.read(cur_chunk)
                    if not block:
                        break
                    consume(block)
            return finish()
        except OSError as exc:
            if exc.errno != errno.ENOMEM or attempt_idx >= len(delays):
                raise
            gc.collect()
            time.sleep(delays[attempt_idx])
    raise RuntimeError(f"Unreachable read retry state for {resolved}")


def _make_digest_consumer() -> tuple[Any, Any]:
    digest = hashlib.sha256()
    return digest.update, digest.hexdigest


def _make_bytes_consumer() -> tuple[Any, Any]:
    parts: list[bytes] = []
    return parts.append, lambda: b"".join(parts)


def _file_stat_key(path: Path) -> tuple[Path, int, tuple[str, int, int, int, int]]:
    resolved = Path(path).resolve()
    st = resolved.stat()
    key = (str(resolved), st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    return resolved, st.st_size, key


def _load_template_bytes_and_sha256(path: Path) -> tuple[str, bytes]:
    """Read small immutable template bytes once per stat signature with bounded cache."""
    resolved, file_size, cache_key = _file_stat_key(path)
    with _SHA256_CACHE_LOCK:
        cached = _TEMPLATE_BYTES_CACHE.get(cache_key)
    if cached is not None:
        return cached

    raw_bytes = _read_resilient(resolved, _make_bytes_consumer)
    hex_digest = hashlib.sha256(raw_bytes).hexdigest()
    with _SHA256_CACHE_LOCK:
        _store_bounded_entry(_SHA256_CACHE, cache_key, hex_digest, _SHA256_CACHE_MAX_ENTRIES)
        if file_size <= _TEMPLATE_BYTES_CACHE_MAX_FILE_BYTES:
            _store_bounded_entry(
                _TEMPLATE_BYTES_CACHE,
                cache_key,
                (hex_digest, raw_bytes),
                _TEMPLATE_BYTES_CACHE_MAX_ENTRIES,
            )
    return hex_digest, raw_bytes


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file strictly read-only, using bounded metadata cache."""
    resolved, file_size, cache_key = _file_stat_key(path)
    with _SHA256_CACHE_LOCK:
        cached = _SHA256_CACHE.get(cache_key)
    if cached is not None:
        return cached

    hex_digest = _read_resilient(resolved, _make_digest_consumer)
    if file_size >= 1_048_576:
        release_file_page_cache(resolved)

    with _SHA256_CACHE_LOCK:
        _store_bounded_entry(_SHA256_CACHE, cache_key, hex_digest, _SHA256_CACHE_MAX_ENTRIES)
    return hex_digest


def slugify_segment(value: str, *, fallback: str = "item", max_len: int = 40) -> str:
    """Normalize text to a clean lowercase filesystem-safe ASCII slug."""
    cleaned = normalize_text(value or "")
    for src, dst in (("ä", "ae"), ("ö", "oe"), ("ü", "ue"), ("ß", "ss"), ("Ä", "ae"), ("Ö", "oe"), ("Ü", "ue")):
        cleaned = cleaned.replace(src, dst)
    ascii_text = (
        unicodedata.normalize("NFKD", cleaned).encode("ascii", "ignore").decode("ascii")
    )
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", ascii_text.lower()).strip("-")
    if len(slug) > max_len:
        slug = slug[:max_len].rstrip("-")
    return slug or fallback


def build_bundle_dirname(
    job: dict[str, Any], *, export_date: str | None = None
) -> str:
    """Build `<YYYY-MM-DD>_<company_slug>_<job_slug>_<job_id>` bundle directory name."""
    date_part = export_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    company_slug = slugify_segment(str(job.get("company") or ""), fallback="company", max_len=36)
    job_slug = slugify_segment(str(job.get("title") or ""), fallback="role", max_len=40)
    raw_id = job.get("id")
    id_part = str(int(raw_id)) if raw_id is not None else "0"
    return f"{date_part}_{company_slug}_{job_slug}_{id_part}"


def clean_slots_for_export(slots: dict[str, str]) -> dict[str, str]:
    """Strip [FACT-n] inline tags and tidy punctuation while preserving slot order."""
    cleaned: dict[str, str] = {}
    for name in REQUIRED_PLACEHOLDERS:
        raw = str(slots.get(name, ""))
        text = strip_fact_tags(raw)
        text = re.sub(r"\s+([.,!?;:])", r"\1", text)
        text = re.sub(r"[ \t]{2,}", " ", text).strip()
        cleaned[name] = text
    return cleaned


TIER_SUBDIR_NAMES: dict[str, str] = {
    "A": "Tier_A",
    "B": "Tier_B",
    "C": "Tier_C",
}


def resolve_tier_subdir_name(tier: Any) -> str:
    """Map a job rank tier ('A', 'B', 'C') to its priority output subfolder name."""
    norm = str(tier or "").strip().upper()
    return TIER_SUBDIR_NAMES.get(norm, "Tier_Other")


def _refresh_job_row(conn: sqlite3.Connection, job: dict[str, Any]) -> dict[str, Any]:
    """Merge live SQLite jobs table metadata so closure/expiry checks reflect DB truth."""
    merged = dict(job)
    raw_id = merged.get("id")
    if raw_id is None:
        return merged
    cols = {
        str(r[1]) for r in conn.execute("PRAGMA table_info(jobs)").fetchall()
    }
    posted_day_expr = "posted_day" if "posted_day" in cols else "NULL AS posted_day"
    row = conn.execute(
        f"""
        SELECT id, apply_url, company, title, description, skills,
               posted_at, {posted_day_expr}, first_seen_at, closed_at, origin, liveness_status, valid_through
          FROM jobs
         WHERE id = ?
        """,
        (int(raw_id),),
    ).fetchone()
    if row is not None:
        db_dict = dict(row)
        for key, val in db_dict.items():
            if val is not None or key not in merged:
                merged[key] = val
    if not str(merged.get("tier") or "").strip():
        has_rank_state = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'rank_state'"
        ).fetchone()
        if has_rank_state is not None:
            rs_row = conn.execute(
                "SELECT tier FROM rank_state WHERE job_id = ?",
                (int(raw_id),),
            ).fetchone()
            if rs_row is not None and rs_row["tier"] is not None:
                merged["tier"] = rs_row["tier"]
    return merged


def check_export_guards(
    conn: sqlite3.Connection,
    job: dict[str, Any],
    draft: DraftLetterResult,
    *,
    critique_workflow: CritiqueWorkflowResult | None = None,
    critic_audit: CriticAuditResult | None = None,
    facts_by_id: dict[str, dict[str, Any]],
    template_spec: TemplateSpec,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Verify Gate 1, Gate 2, marker freedom, and live closure/expiry guards before export."""
    merged_job = _refresh_job_row(conn, job)
    reasons: list[str] = []

    if draft.export_blocked:
        reasons.append("Draft is flagged export_blocked=True.")

    if not draft.gate1_passed:
        reasons.append("Gate 1 deterministic check failed on draft.")

    # Live deterministic Gate 1 verification against current slots (zero stale bypass).
    live_gate1 = validate_draft(
        {
            "language": draft.language,
            "posting_requests_salary": draft.posting_requests_salary,
            "slots": draft.slots,
        },
        facts_by_id=facts_by_id,
        template_spec=template_spec,
    )
    if not live_gate1.get("passed"):
        viol_codes = ", ".join(
            str(v.get("category") or v.get("code") or "violation")
            for v in (live_gate1.get("violations") or [])[:5]
        )
        reasons.append(f"Live Gate 1 verification failed ({viol_codes}).")

    # Gate 2 Critic guard.
    if critique_workflow is not None:
        if critique_workflow.export_blocked or not critique_workflow.passed:
            reasons.append("Gate 2 Critic workflow did not pass or is export_blocked.")
        effective_audit = critique_workflow.audit
    elif critic_audit is not None:
        effective_audit = critic_audit
    else:
        effective_audit = None

    if effective_audit is None:
        reasons.append("Gate 2 Critic audit result is missing.")
    elif not effective_audit.passed:
        reasons.append(
            f"Gate 2 Critic audit failed ({len(effective_audit.violations)} violation(s))."
        )

    # Check for [[Check this]] or unresolved template markers anywhere in slots/flag.
    if draft.flag == CHECK_THIS_FLAG or (
        critique_workflow is not None and critique_workflow.flag == CHECK_THIS_FLAG
    ):
        reasons.append(f"Draft carries manual review flag {CHECK_THIS_FLAG}.")

    for slot_name, val in draft.slots.items():
        sval = str(val or "")
        if CHECK_THIS_FLAG in sval:
            reasons.append(f"Flag {CHECK_THIS_FLAG} found in slot '{slot_name}'.")
        elif "{{" in sval or "}}" in sval or "[[" in sval or "]]" in sval:
            reasons.append(f"Unresolved bracket/brace marker in slot '{slot_name}'.")

    # Job closure / liveness / schema.org expiry guards.
    if str(merged_job.get("closed_at") or "").strip():
        reasons.append(f"Job is closed in ledger (closed_at={merged_job.get('closed_at')!r}).")

    raw_live = merged_job.get("liveness_status")
    if raw_live is not None and str(raw_live).strip():
        try:
            code = int(raw_live)
        except (TypeError, ValueError):
            code = 0
        if code in (404, 410):
            reasons.append(f"Job URL returned gone/not-found HTTP {code}.")

    if is_valid_through_expired(merged_job.get("valid_through")):
        reasons.append(
            f"Job schema.org validThrough expired ({merged_job.get('valid_through')!r})."
        )

    posted_day = str(merged_job.get("posted_day") or "").strip()
    if not posted_day and merged_job.get("posted_at"):
        _norm, parsed_day = normalize_posted_at(merged_job.get("posted_at"), tz_name=DEFAULT_TIMEZONE)
        posted_day = parsed_day or ""
    if posted_day:
        cutoff_day = rolling_cutoff_day(max_age_days=DEFAULT_FRESHNESS_DAYS, tz_name=DEFAULT_TIMEZONE)
        if posted_day < cutoff_day:
            reasons.append(
                f"Job posted_day {posted_day!r} is older than {DEFAULT_FRESHNESS_DAYS}-day cutoff {cutoff_day!r}."
            )

    return len(reasons) == 0, reasons, merged_job


def _replace_spans_in_paragraph(
    paragraph: Any, replacements: Sequence[tuple[str, str]]
) -> int:
    """Replace strings across split w:r runs in-place without destroying formatting or drawings."""
    total_replaced = 0
    for old_text, new_text in replacements:
        if not old_text:
            continue
        while True:
            t_elements: list[Any] = []
            for run in paragraph.runs:
                # Skip runs containing drawings/pictures so embedded signature image stays intact.
                if run._element.xpath(".//*[local-name()='drawing' or local-name()='pict']"):
                    continue
                for t_elem in run._element.findall(qn("w:t")):
                    t_elements.append(t_elem)

            if not t_elements:
                break

            spans: list[tuple[Any, int, int, str]] = []
            cursor = 0
            for t_elem in t_elements:
                txt = t_elem.text or ""
                end = cursor + len(txt)
                spans.append((t_elem, cursor, end, txt))
                cursor = end

            joined = "".join(item[3] for item in spans)
            match_idx = joined.find(old_text)
            if match_idx == -1:
                break

            match_end = match_idx + len(old_text)
            overlapping = [
                (i, item)
                for i, item in enumerate(spans)
                if item[2] > match_idx and item[1] < match_end
            ]
            if not overlapping:
                break

            first_i, (first_t, first_start, first_end, first_txt) = overlapping[0]
            last_i, (last_t, last_start, last_end, last_txt) = overlapping[-1]
            prefix = first_txt[: match_idx - first_start]
            suffix = last_txt[match_end - last_start :]

            xml_space_attr = "{http://www.w3.org/XML/1998/namespace}space"

            def _set_t_text(el: Any, val: str) -> None:
                el.text = val
                if val and (val[0].isspace() or val[-1].isspace()):
                    el.set(xml_space_attr, "preserve")
                elif xml_space_attr in el.attrib:
                    del el.attrib[xml_space_attr]

            if first_i == last_i:
                _set_t_text(first_t, f"{prefix}{new_text}{suffix}")
            else:
                _set_t_text(first_t, f"{prefix}{new_text}")
                for mid_idx in range(first_i + 1, last_i):
                    _set_t_text(spans[mid_idx][0], "")
                _set_t_text(last_t, suffix)

            total_replaced += 1
    return total_replaced


def _iter_all_docx_paragraphs(doc: Document) -> list[Any]:
    paragraphs: list[Any] = list(doc.paragraphs)
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                paragraphs.extend(cell.paragraphs)
    for section in doc.sections:
        for container in (
            section.header,
            section.first_page_header,
            section.even_page_header,
            section.footer,
            section.first_page_footer,
            section.even_page_footer,
        ):
            paragraphs.extend(container.paragraphs)
            for table in container.tables:
                for row in table.rows:
                    for cell in row.cells:
                        paragraphs.extend(cell.paragraphs)
    return paragraphs


def _resolve_sender_placeholders(settings: dict[str, Any] | None) -> list[tuple[str, str]]:
    """Build sender-identity placeholder replacements from settings.json profile."""
    eff_settings = settings
    if eff_settings is None and DEFAULT_SETTINGS_PATH.exists():
        try:
            eff_settings = json.loads(DEFAULT_SETTINGS_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            eff_settings = {}
    profile = (eff_settings or {}).get("profile") or {}
    display_name = normalize_text(str(profile.get("displayName") or "")) or "Candidate Name"
    header_line = normalize_text(str(profile.get("headerLine") or ""))
    sender_city = normalize_text(str(profile.get("senderCity") or ""))
    return [
        ("{{candidate_name}}", display_name),
        ("{{candidate_header}}", header_line),
        ("{{sender_city}}", sender_city),
    ]


def render_cover_letter_docx(
    slots: dict[str, str],
    language: str,
    staged_docx_path: Path,
    *,
    template_docx_path: Path = DEFAULT_TEMPLATE_DOCX,
    settings: dict[str, Any] | None = None,
) -> tuple[str, dict[str, str]]:
    """Render clean cover_letter.docx strictly from read-only template via BytesIO."""
    if not template_docx_path.exists():
        raise FileNotFoundError(f"DOCX template not found: {template_docx_path}")

    template_sha_before, raw_bytes = _load_template_bytes_and_sha256(template_docx_path)
    doc = Document(BytesIO(raw_bytes))

    cleaned_slots = clean_slots_for_export(slots)
    slot_replacements = [(f"{{{{{name}}}}}", cleaned_slots[name]) for name in REQUIRED_PLACEHOLDERS]
    sender_replacements = _resolve_sender_placeholders(settings)

    paragraphs = _iter_all_docx_paragraphs(doc)
    for para in paragraphs:
        # 1. Translate fixed German template boilerplate FIRST if language == "en".
        if language == "en":
            _replace_spans_in_paragraph(para, EN_FIXED_ANCHOR_REPLACEMENTS)
        # 2. Expand all {{slot}} and sender placeholders preserving exact XML run formatting & drawings.
        _replace_spans_in_paragraph(para, slot_replacements)
        _replace_spans_in_paragraph(para, sender_replacements)

    staged_docx_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(staged_docx_path)

    template_sha_after = sha256_file(template_docx_path)
    if template_sha_after != template_sha_before:
        raise RuntimeError("Template DOCX checksum changed unexpectedly during rendering!")

    return template_sha_before, cleaned_slots


def _count_pdf_pages_with_soffice(docx_path: Path) -> tuple[int, str] | None:
    """If LibreOffice soffice is installed, convert to temp PDF and count exact rendered pages."""
    soffice_bin = shutil.which("soffice") or shutil.which("libreoffice")
    if not soffice_bin:
        return None
    with tempfile.TemporaryDirectory(prefix="zyren_pdf_") as tmp_dir:
        proc = subprocess.run(
            [
                soffice_bin,
                "--headless",
                "--norestore",
                "--convert-to",
                "pdf",
                "--outdir",
                tmp_dir,
                str(docx_path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"soffice PDF conversion failed (rc={proc.returncode}): {proc.stderr.strip()}"
            )
        pdf_files = list(Path(tmp_dir).glob("*.pdf"))
        if not pdf_files:
            raise RuntimeError("soffice succeeded but produced no PDF file")
        pdf_bytes = pdf_files[0].read_bytes()
        # Try pdfinfo first if available, else count /Type /Page leaf objects cleanly.
        pdfinfo_bin = shutil.which("pdfinfo")
        if pdfinfo_bin:
            info = subprocess.run(
                [pdfinfo_bin, str(pdf_files[0])],
                capture_output=True,
                text=True,
                timeout=10,
            )
            m = re.search(r"(?m)^Pages:\s*(\d+)\s*$", info.stdout)
            if m:
                return int(m.group(1)), "soffice_pdfinfo"
        page_hits = len(re.findall(rb"/Type\s*/Page(?:\b|[^s])", pdf_bytes))
        return max(1, page_hits), "soffice_pdf_regex"


def verify_rendered_docx(
    docx_path: Path,
    *,
    language: str,
    cleaned_slots: dict[str, str],
) -> dict[str, Any]:
    """Reopen rendered DOCX and assert signature image, zero markers, anchors, and <= 1 A4 page."""
    errors: list[str] = []
    if not docx_path.exists():
        raise FileNotFoundError(f"Rendered DOCX missing: {docx_path}")

    with zipfile.ZipFile(docx_path, "r") as zf:
        names = set(zf.namelist())
        sig_member = next(
            (cand for cand in SIGNATURE_MEDIA_CANDIDATES if cand in names and len(zf.read(cand)) > 0),
            None,
        )
        has_sig_media = sig_member is not None
        rels_xml = (
            zf.read("word/_rels/document.xml.rels").decode("utf-8", errors="replace")
            if "word/_rels/document.xml.rels" in names
            else ""
        )
        doc_xml = (
            zf.read("word/document.xml").decode("utf-8", errors="replace")
            if "word/document.xml" in names
            else ""
        )
        has_header_xml = any(
            n.startswith("word/header") and n.endswith(".xml") for n in names
        )

    sig_rel_target = sig_member.removeprefix("word/") if sig_member else "media/image1.jpeg"
    sig_rel_match = re.search(
        rf'Id="(rId\d+)"[^>]+Target="{re.escape(sig_rel_target)}"|Target="{re.escape(sig_rel_target)}"[^>]+Id="(rId\d+)"',
        rels_xml,
    )
    sig_rid = (sig_rel_match.group(1) or sig_rel_match.group(2)) if sig_rel_match else None
    has_sig_drawing = bool(
        sig_rid and sig_rid in doc_xml and ("<w:drawing" in doc_xml or "<w:pict" in doc_xml)
    )

    if not has_sig_media:
        errors.append("Embedded signature binary (word/media/image1.*) missing or empty.")
    if not has_sig_drawing:
        errors.append("Signature <w:drawing> blip relationship missing in word/document.xml.")
    if not has_header_xml:
        errors.append("Document header XML missing from rendered DOCX.")

    explicit_page_breaks = len(re.findall(r'w:type="page"|<w:pageBreakBefore\b', doc_xml))
    if explicit_page_breaks > 0:
        errors.append(f"Found {explicit_page_breaks} explicit page break elements in DOCX XML.")

    reopened = Document(docx_path)
    all_paras = _iter_all_docx_paragraphs(reopened)
    full_reopened_text = "\n".join(p.text for p in all_paras)

    unresolved = _UNRESOLVED_MARKER_RE.findall(full_reopened_text)
    if unresolved:
        errors.append(f"Found unresolved markers in rendered DOCX: {unresolved[:5]}")

    expected_signoff = "Sincerely," if language == "en" else "Mit freundlichen Grüßen"
    expected_attach = "Attachments" if language == "en" else "Anlagen"
    if expected_signoff not in full_reopened_text:
        errors.append(f"Expected sign-off {expected_signoff!r} missing from rendered DOCX.")
    if expected_attach not in full_reopened_text:
        errors.append(f"Expected attachment label {expected_attach!r} missing from rendered DOCX.")
    if language == "en" and "Application for " not in full_reopened_text:
        errors.append("Expected English subject prefix 'Application for ' missing.")
    if language == "de" and "Bewerbung als " not in full_reopened_text:
        errors.append("Expected German subject prefix 'Bewerbung als ' missing.")

    # Verify every dynamic slot string actually rendered (non-empty).
    body_text = "\n".join(p.text for p in reopened.paragraphs)
    for slot_name in ALL_BODY_SLOTS:
        val = cleaned_slots.get(slot_name, "")
        if val and val not in body_text:
            errors.append(f"Cleaned slot {slot_name!r} text did not appear cleanly in reopened DOCX.")

    # Geometry & 1-page verification from reopened DOCX paragraphs & actual section dimensions.
    sec_count = len(reopened.sections)
    if sec_count != 1:
        errors.append(f"Expected 1 DOCX section for 1-page DIN layout, got {sec_count}.")

    sec = reopened.sections[0]
    page_w_mm = float(sec.page_width.mm)
    page_h_mm = float(sec.page_height.mm)
    printable_w_mm = max(50.0, page_w_mm - float(sec.left_margin.mm) - float(sec.right_margin.mm))
    printable_h_mm = max(100.0, page_h_mm - float(sec.top_margin.mm) - float(sec.bottom_margin.mm))
    # Proportional Calibri 11pt average char advance is ~1.94mm on 165mm DIN printable width (~85 chars/line);
    # single-spaced Calibri 11pt baseline pitch is ~13.0pt (~4.58mm), 14pt bold subject ~16.5pt (~5.80mm).
    chars_per_line = max(50, int(printable_w_mm / 1.94))

    non_empty_paras = [p.text for p in reopened.paragraphs if p.text.strip()]
    total_chars = sum(len(normalize_text(p)) for p in non_empty_paras)

    # Trim trailing blank spacer paragraphs after the final content line (they do not cause page 2).
    active_paras = list(reopened.paragraphs)
    while active_paras and not active_paras[-1].text.strip():
        active_paras.pop()

    wrapped_lines = 0
    used_height_mm = 0.0
    for idx, p in enumerate(active_paras):
        txt = normalize_text(p.text)
        is_subject = idx == 7 or any(
            r.font.size is not None and r.font.size.pt >= 13.5 for r in p.runs
        )
        line_h_mm = 5.80 if is_subject else 4.58
        line_cap = max(40, int(chars_per_line * (11.0 / 14.0))) if is_subject else chars_per_line
        if not txt:
            para_lines = 1
        else:
            # Simulate word-aware line wrapping conservatively.
            lines_here = 1
            col = 0
            for word in txt.split(" "):
                wlen = len(word)
                if col == 0:
                    if wlen <= line_cap:
                        col = wlen
                    else:
                        extra, col = divmod(wlen, line_cap)
                        lines_here += extra
                elif col + 1 + wlen <= line_cap:
                    col += 1 + wlen
                else:
                    lines_here += 1
                    if wlen <= line_cap:
                        col = wlen
                    else:
                        extra, col = divmod(wlen, line_cap)
                        lines_here += extra
            para_lines = lines_here
        wrapped_lines += para_lines
        used_height_mm += para_lines * line_h_mm

    body_words = sum(len(cleaned_slots.get(s, "").split()) for s in ALL_BODY_SLOTS)

    soffice_result = _count_pdf_pages_with_soffice(docx_path)
    if soffice_result is not None:
        pages, page_method = soffice_result
    else:
        page_method = "a4_din_geometry_plus_xml"
        fits_one_page = (
            explicit_page_breaks == 0
            and total_chars <= MAX_TOTAL_CHARS
            and body_words <= MAX_BODY_WORDS
            and used_height_mm <= printable_h_mm
            and wrapped_lines <= 50
        )
        pages = 1 if fits_one_page else 2

    if pages > MAX_PAGES:
        errors.append(
            f"Rendered DOCX exceeds 1-page limit (pages={pages}, height={used_height_mm:.1f}/{printable_h_mm:.1f}mm, "
            f"chars={total_chars}/{MAX_TOTAL_CHARS}, body_words={body_words}/{MAX_BODY_WORDS}, wrapped_lines={wrapped_lines})."
        )

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "signature_media_ok": has_sig_media,
        "signature_drawing_ok": has_sig_drawing,
        "header_xml_ok": has_header_xml,
        "explicit_page_breaks": explicit_page_breaks,
        "unresolved_markers_count": len(unresolved),
        "sections_count": sec_count,
        "printable_width_mm": round(printable_w_mm, 2),
        "printable_height_mm": round(printable_h_mm, 2),
        "estimated_height_mm": round(used_height_mm, 2),
        "total_rendered_chars": total_chars,
        "dynamic_body_words": body_words,
        "wrapped_lines_estimate": wrapped_lines,
        "pages": pages,
        "page_check_method": page_method,
    }


def _render_job_txt(job: dict[str, Any]) -> str:
    lines = [
        f"Job ID: {job.get('id')}",
        f"Title: {job.get('title') or ''}",
        f"Company: {job.get('company') or ''}",
        f"Apply URL: {job.get('apply_url') or ''}",
        f"Origin: {job.get('origin') or ''}",
        f"Posted At: {job.get('posted_at') or ''}",
        f"First Seen At: {job.get('first_seen_at') or ''}",
        f"Valid Through: {job.get('valid_through') or ''}",
        f"Liveness Status: {job.get('liveness_status') or ''}",
        f"Skills: {job.get('skills') or ''}",
        "",
        "--- Full Description ---",
        str(job.get("description") or "").strip(),
        "",
    ]
    return "\n".join(lines)


def _render_gaps_md(
    job: dict[str, Any],
    draft: DraftLetterResult,
    critique_workflow: CritiqueWorkflowResult | None,
    critic_audit: CriticAuditResult | None,
    facts_by_id: dict[str, dict[str, Any]],
) -> str:
    same_family = bool(
        (critique_workflow and critique_workflow.same_family_degraded)
        or draft.same_family_degraded
    )
    approval_req = bool(
        (critique_workflow and critique_workflow.approval_required)
        or (critic_audit and critic_audit.approval_required)
        or draft.approval_required
    )
    lines = [
        f"# Application Gaps & Provenance: {job.get('title') or 'Role'} at {job.get('company') or 'Company'}",
        "",
        f"- **Job ID:** `{job.get('id')}`",
        f"- **Language:** `{draft.language}`",
        f"- **Drafter Model:** `{draft.model_used}` (fallback used: `{draft.fallback_used}`)",
        f"- **Critic Model:** `{(critique_workflow.audit.model_used if critique_workflow else critic_audit.model_used if critic_audit else 'n/a')}`",
        f"- **Same-Family Degraded:** `{same_family}`",
        f"- **Approval Required:** `{approval_req}`",
        "",
        "## Missing Requirements / Potential Gaps",
        "",
    ]
    if not draft.gaps:
        lines.append("- None identified against the confirmed CV facts.")
    else:
        for gap in draft.gaps:
            sev = gap.get("severity") or "unclear"
            req = gap.get("requirement") or ""
            reason = gap.get("reason") or ""
            lines.append(f"- **[{sev}]** {req} — {reason}")

    lines.extend(["", "## Cited Verified Facts (`[FACT-n]` Provenance)", ""])
    for fid in draft.cited_fact_ids:
        entry = facts_by_id.get(fid)
        if entry:
            lines.append(f"- **`[{fid}]`** ({entry.get('section', 'cv')}): {entry.get('text', '')}")
        else:
            lines.append(f"- **`[{fid}]`**: *(not found in map)*")
    lines.append("")
    return "\n".join(lines)


def export_application_bundle(
    conn: sqlite3.Connection,
    job: dict[str, Any],
    draft: DraftLetterResult,
    *,
    critique_workflow: CritiqueWorkflowResult | None = None,
    critic_audit: CriticAuditResult | None = None,
    facts_by_id: dict[str, dict[str, Any]] | None = None,
    facts_path: Path = DEFAULT_FACTS_JSON,
    template_md_path: Path = DEFAULT_TEMPLATE_MD,
    template_docx_path: Path = DEFAULT_TEMPLATE_DOCX,
    out_dir: Path = DEFAULT_OUT_DIR,
    backup_path: Path | None = DEFAULT_BACKUP_PATH,
    export_date: str | None = None,
    settings: dict[str, Any] | None = None,
) -> ExportBundleResult:
    """Enforce Gate 1/Gate 2/liveness guards, verify 1-page DOCX, and atomically swap 4-artifact bundle."""
    if facts_by_id is None:
        _, loaded_facts = load_confirmed_facts(conn, facts_path=facts_path)
        facts_map = {str(f["id"]): dict(f) for f in loaded_facts}
        if not facts_map and facts_path.exists():
            facts_map = {
                fid: val
                for fid, val in load_facts_map(facts_path).items()
                if val.get("confirmed")
            }
    else:
        facts_map = facts_by_id

    spec = load_template_spec(template_md_path)
    allowed, block_reasons, merged_job = check_export_guards(
        conn,
        job,
        draft,
        critique_workflow=critique_workflow,
        critic_audit=critic_audit,
        facts_by_id=facts_map,
        template_spec=spec,
    )

    if not allowed:
        return ExportBundleResult(
            exported=False,
            export_blocked=True,
            block_reasons=block_reasons,
            bundle_dir=None,
            docx_path=None,
            job_txt_path=None,
            gaps_md_path=None,
            check_report_path=None,
            template_sha256=sha256_file(template_docx_path) if template_docx_path.exists() else None,
            docx_verification={"passed": False, "errors": block_reasons},
        )

    tier_subdir = resolve_tier_subdir_name(merged_job.get("tier"))
    tier_dir = out_dir / tier_subdir
    tier_dir.mkdir(parents=True, exist_ok=True)
    bundle_name = build_bundle_dirname(merged_job, export_date=export_date)
    target_dir = tier_dir / bundle_name
    raw_job_id = merged_job.get("id")
    job_id_tag = str(int(raw_job_id)) if raw_job_id is not None else "0"

    staging_dir = Path(tempfile.mkdtemp(prefix=f".tmp_{job_id_tag}_", dir=tier_dir))
    template_sha: str | None = None
    verification: dict[str, Any] = {}

    try:
        staged_docx = staging_dir / "cover_letter.docx"
        template_sha, cleaned_slots = render_cover_letter_docx(
            draft.slots,
            draft.language,
            staged_docx,
            template_docx_path=template_docx_path,
            settings=settings,
        )

        verification = verify_rendered_docx(
            staged_docx,
            language=draft.language,
            cleaned_slots=cleaned_slots,
        )
        if not verification.get("passed"):
            err_reasons = [
                f"DOCX verification failed: {err}" for err in (verification.get("errors") or [])
            ]
            return ExportBundleResult(
                exported=False,
                export_blocked=True,
                block_reasons=err_reasons,
                bundle_dir=None,
                docx_path=None,
                job_txt_path=None,
                gaps_md_path=None,
                check_report_path=None,
                template_sha256=template_sha,
                docx_verification=verification,
            )

        staged_job_txt = staging_dir / "job.txt"
        staged_job_txt.write_text(_render_job_txt(merged_job), encoding="utf-8")

        staged_gaps_md = staging_dir / "gaps.md"
        staged_gaps_md.write_text(
            _render_gaps_md(merged_job, draft, critique_workflow, critic_audit, facts_map),
            encoding="utf-8",
        )

        effective_audit = (
            critique_workflow.audit if critique_workflow is not None else critic_audit
        )
        same_family = bool(
            (critique_workflow and critique_workflow.same_family_degraded)
            or (effective_audit and effective_audit.same_family_degraded)
            or draft.same_family_degraded
        )
        approval_req = bool(
            (critique_workflow and critique_workflow.approval_required)
            or (effective_audit and effective_audit.approval_required)
            or draft.approval_required
        )
        check_report = {
            "job_id": int(raw_job_id) if raw_job_id is not None else None,
            "tier": str(merged_job.get("tier") or "").strip().upper() or None,
            "tier_folder": tier_subdir,
            "company": merged_job.get("company"),
            "title": merged_job.get("title"),
            "language": draft.language,
            "template_sha256": template_sha,
            "drafter_model": draft.model_used,
            "primary_model": draft.primary_model,
            "fallback_used": draft.fallback_used,
            "critic_model": effective_audit.model_used if effective_audit else None,
            "same_family_degraded": same_family,
            "approval_required": approval_req,
            "repair_retry_used": (
                critique_workflow.repair_retry_used
                if critique_workflow is not None
                else draft.repair_retry_used
            ),
            "cited_fact_ids": list(draft.cited_fact_ids),
            "gaps_count": len(draft.gaps),
            "gate1": draft.gate1,
            "gate2": effective_audit.to_dict() if effective_audit else None,
            "docx_verification": verification,
            "bundle_dir": str(target_dir),
            "exported_at": utc_now_iso(),
        }
        staged_report = staging_dir / "check_report.json"
        staged_report.write_text(
            json.dumps(check_report, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        # Atomic swap inside tier_dir (same filesystem).
        backup_old: Path | None = None
        if target_dir.exists():
            backup_old = Path(tempfile.mkdtemp(prefix=f".old_{job_id_tag}_", dir=tier_dir))
            shutil.rmtree(backup_old)
            os.replace(target_dir, backup_old)
        try:
            os.replace(staging_dir, target_dir)
        except Exception:
            if backup_old is not None and backup_old.exists() and not target_dir.exists():
                os.replace(backup_old, target_dir)
            raise
        else:
            if backup_old is not None and backup_old.exists():
                shutil.rmtree(backup_old, ignore_errors=True)

        final_docx = target_dir / "cover_letter.docx"
        if raw_job_id is not None:
            with conn:
                conn.execute(
                    """
                    UPDATE outputs
                       SET path = ?,
                           included = 1
                     WHERE job_id = ? AND kind = 'letter'
                    """,
                    (str(final_docx), int(raw_job_id)),
                )
            if backup_path is not None:
                backup_ledger(conn, backup_path=backup_path)

        return ExportBundleResult(
            exported=True,
            export_blocked=False,
            block_reasons=[],
            bundle_dir=target_dir,
            docx_path=final_docx,
            job_txt_path=target_dir / "job.txt",
            gaps_md_path=target_dir / "gaps.md",
            check_report_path=target_dir / "check_report.json",
            template_sha256=template_sha,
            docx_verification=verification,
        )
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 6 atomic DOCX render and export bundle")
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--backup-path", type=Path, default=DEFAULT_BACKUP_PATH)
    parser.add_argument("--facts-path", type=Path, default=DEFAULT_FACTS_JSON)
    parser.add_argument("--template-md", type=Path, default=DEFAULT_TEMPLATE_MD)
    parser.add_argument("--template-docx", type=Path, default=DEFAULT_TEMPLATE_DOCX)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--job-id", type=int, required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    args = _parse_args(argv)
    conn = connect(db_path=args.db_path)
    try:
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (args.job_id,)).fetchone()
        if row is None:
            print(json.dumps({"error": f"Job ID {args.job_id} not found"}), file=sys.stderr)
            return 2
        out_row = conn.execute(
            "SELECT body FROM outputs WHERE job_id = ? AND kind = 'letter'",
            (args.job_id,),
        ).fetchone()
        if out_row is None or not out_row["body"]:
            print(
                json.dumps({"error": f"No letter output found for job ID {args.job_id}"}),
                file=sys.stderr,
            )
            return 2
        saved_draft = _load_saved_draft(conn, args.job_id)
        assert saved_draft is not None
        body = json.loads(out_row["body"])
        g2 = body.get("gate2")
        critic_audit = None
        if isinstance(g2, dict):
            critic_audit = CriticAuditResult(
                passed=bool(g2.get("passed")),
                violations=list(g2.get("violations") or []),
                summary=str(g2.get("summary") or ""),
                model_used=str(g2.get("model_used") or ""),
                critic_family=str(g2.get("critic_family") or ""),
                drafter_model=str(g2.get("drafter_model") or saved_draft.model_used),
                same_family_degraded=bool(g2.get("same_family_degraded")),
                approval_required=bool(g2.get("approval_required")),
                json_retry_used=bool(g2.get("json_retry_used")),
                attempts=list(g2.get("attempts") or []),
                usage=dict(g2.get("usage") or {}),
            )

        res = export_application_bundle(
            conn,
            dict(row),
            saved_draft,
            critic_audit=critic_audit,
            facts_path=args.facts_path,
            template_md_path=args.template_md,
            template_docx_path=args.template_docx,
            out_dir=args.out_dir,
            backup_path=args.backup_path,
        )
        print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
        return 0 if res.exported else 1
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
