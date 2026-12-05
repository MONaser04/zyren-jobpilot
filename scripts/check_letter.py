"""Gate 1 deterministic cover-letter validator (section lock, 8 checkDraft categories, checkStyle, 1-page cap)."""

from __future__ import annotations

import argparse
import json
import re
import sys
import textwrap
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Final

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from common.textnorm import normalize_text, scrub_contact_pii

DEFAULT_TEMPLATE_MD: Final[Path] = Path("/workspace/template/cover-letter.template.md")
DEFAULT_RULES_MD: Final[Path] = Path("/workspace/template/cover-letter.rules.md")
DEFAULT_FACTS_JSON: Final[Path] = Path("/workspace/data/facts.json")

MAX_PAGES: Final[int] = 1
MAX_TOTAL_CHARS: Final[int] = 2100
MAX_BODY_WORDS: Final[int] = 300
MAX_ESTIMATED_LINES: Final[int] = 49
CHARS_PER_A4_LINE: Final[int] = 90
CHARS_PER_SUBJECT_LINE: Final[int] = 70
FIXED_STRUCTURAL_LINES: Final[int] = 27
_SIG_MARKER_RE: Final[re.Pattern[str]] = re.compile(r"\[Embedded Signature Image:[^\]]+\]")

SLOT_CHAR_CAPS: Final[dict[str, int]] = {
    "company_name": 80,
    "department_name": 80,
    "contact_person": 80,
    "company_street": 80,
    "postal_code": 16,
    "city": 60,
    "current_date": 32,
    "job_title": 80,
    "reference_and_source_line": 100,
    "salutation": 80,
    "opening_hook": 220,
    "academic_skill_bridge": 240,
    "practical_experience_paragraph": 450,
    "company_fit_value_paragraph": 380,
    "closing_availability_and_cta": 200,
}

REQUIRED_PLACEHOLDERS: Final[tuple[str, ...]] = tuple(SLOT_CHAR_CAPS.keys())

FACTUAL_BODY_SLOTS: Final[tuple[str, ...]] = (
    "opening_hook",
    "academic_skill_bridge",
    "practical_experience_paragraph",
    "company_fit_value_paragraph",
)
ALL_BODY_SLOTS: Final[tuple[str, ...]] = FACTUAL_BODY_SLOTS + (
    "closing_availability_and_cta",
)

BANNED_HEDGING_DE: Final[tuple[str, ...]] = (
    "würde",
    "würden",
    "könnte",
    "könnten",
    "hätte",
    "hätten",
    "möchte",
    "möchten",
    "dürfte",
    "dürften",
    "sollte",
    "sollten",
)
BANNED_HEDGING_EN: Final[tuple[str, ...]] = (
    "would like to",
    "could potentially",
    "might be able to",
    "hopefully",
)
BANNED_CLICHES: Final[tuple[str, ...]] = (
    "mit großem interesse habe ich",
    "hiermit bewerbe ich mich",
    "über den tellerrand",
    "hands-on-mentalität",
    "dynamisches team",
    "teamfähig und kommunikativ",
    "i am thrilled to apply",
    "i am excited to apply",
    "passionate self-starter",
    "fast-paced environment",
    "leverage synergies",
    "delve",
    "spearheaded",
)
SALARY_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"(?i)\bgehaltsvorstellung(?:en)?\b"),
    re.compile(r"(?i)\bgehaltswunsch\b"),
    re.compile(r"(?i)\bbruttojahresgehalt\b"),
    re.compile(r"(?i)\bstundenlohn\b"),
    re.compile(r"(?i)\bsalary\s+expectation(?:s)?\b"),
    re.compile(r"(?i)\bcompensation\s+expectation(?:s)?\b"),
    re.compile(r"(?i)\b(?:eur|€|\$)\s*/\s*(?:jahr|monat|stunde|year|month|hour)\b"),
)

_FACT_TAG_RE: Final[re.Pattern[str]] = re.compile(r"\[FACT-(\d+)\]")
_UNRESOLVED_MUSTACHE_RE: Final[re.Pattern[str]] = re.compile(r"\{\{[^}]+\}\}")
_UNRESOLVED_BRACKET_RE: Final[re.Pattern[str]] = re.compile(
    r"\[\[.*?\]\]|\[(?!FACT-\d+\])[^\]]+\]"
)
_NUMBER_RE: Final[re.Pattern[str]] = re.compile(r"(?<![A-Za-z\-])\d+(?:[.,]\d+)?")
_WORD_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-zÄÖÜäöüß0-9][A-Za-zÄÖÜäöüß0-9+#./\-]*")
_STOPWORDS: Final[frozenset[str]] = frozenset(
    {
        "aber", "als", "also", "am", "an", "and", "arbeit", "arbeiten", "are", "as",
        "at", "auch", "auf", "aus", "bei", "beim", "bereich", "bin", "bis", "bringe",
        "by", "dabei", "dadurch", "damit", "darauf", "darüber", "das", "dass", "de",
        "dem", "den", "der", "des", "die", "dies", "diese", "dieser", "durch", "ein",
        "eine", "einem", "einen", "einer", "er", "erfahrung", "es", "for", "from", "für",
        "gerne", "gut", "gute", "guten", "habe", "haben", "hat", "hierbei", "ich", "ihm",
        "ihn", "ihnen", "ihr", "ihre", "ihrem", "ihren", "im", "in", "ins",
        "insbesondere", "is", "ist", "kann", "kenntnisse", "konnte", "mein", "meine",
        "meinem", "meinen", "meiner", "mit", "nach", "nicht", "noch", "nur", "nutze",
        "of", "on", "or", "role", "seit", "setze", "sich", "sie", "sind", "so",
        "sowie", "team", "that", "the", "this", "to", "und", "uns", "unter",
        "unterstütze", "unterstützen", "verbinde", "very", "vom", "von", "vor", "war",
        "well", "werden", "wie", "wir", "with", "work", "working", "während", "zu",
        "zum", "zur", "über",
    }
)


@dataclass(frozen=True, slots=True)
class GateViolation:
    """Single deterministic Gate 1 violation."""

    category: str
    slot: str
    message: str


@dataclass(frozen=True, slots=True)
class TemplateSpec:
    """Locked section order and anchor blocks parsed from cover-letter.template.md."""

    section_order: tuple[str, ...]
    layouts: dict[str, dict[str, str]]


def load_template_spec(template_path: Path = DEFAULT_TEMPLATE_MD) -> TemplateSpec:
    """Parse locked section order and language layouts from cover-letter.template.md."""
    raw = template_path.read_text(encoding="utf-8")

    order_block = re.search(
        r"## Locked Section Order\s*(.*?)\s*---", raw, flags=re.DOTALL
    )
    if not order_block:
        raise ValueError(f"Could not find Locked Section Order in {template_path}")
    section_order = tuple(
        re.findall(r"^\d+\.\s+`([^`]+)`", order_block.group(1), flags=re.MULTILINE)
    )
    if not section_order:
        raise ValueError(f"Empty Locked Section Order in {template_path}")

    layouts: dict[str, dict[str, str]] = {}
    lang_sections = re.split(
        r"^## (?:German|English) Layout \(`lang:\s*(de|en)`.*?\)$",
        raw,
        flags=re.MULTILINE,
    )
    # lang_sections = [preamble, 'de', body_de, 'en', body_en_plus_tail]
    for idx in range(1, len(lang_sections) - 1, 2):
        lang = lang_sections[idx].strip()
        body = lang_sections[idx + 1]
        sec_blocks = re.findall(
            r"### \d+\.\s+`([^`]+)`\s+```text\s*(.*?)\s*```",
            body,
            flags=re.DOTALL,
        )
        layouts[lang] = {name: text.strip() for name, text in sec_blocks}
        if tuple(layouts[lang].keys()) != section_order:
            raise ValueError(
                f"Layout '{lang}' sections {tuple(layouts[lang].keys())} "
                f"do not match locked order {section_order}"
            )

    if "de" not in layouts or "en" not in layouts:
        raise ValueError(f"Expected both 'de' and 'en' layouts in {template_path}")
    return TemplateSpec(section_order=section_order, layouts=layouts)


def load_facts_map(facts_path: Path = DEFAULT_FACTS_JSON) -> dict[str, dict[str, Any]]:
    """Load facts.json keyed by FACT-n ID."""
    payload = json.loads(facts_path.read_text(encoding="utf-8"))
    items = payload["facts"] if isinstance(payload, dict) else payload
    return {str(item["id"]): item for item in items}


def strip_fact_tags(text: str) -> str:
    """Remove [FACT-n] markers and normalize whitespace for length/word budgeting."""
    cleaned = _FACT_TAG_RE.sub("", text)
    cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)
    return normalize_text(cleaned)


_SENTENCE_SPLIT_ABBREV_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)(?:\b(?:b\.?\s*sc|b\.?\s*a|m\.?\s*sc|m\.?\s*a|ph\.?\s*d|z\.?\s*b|"
    r"d\.?\s*h|u\.?\s*a|o\.?\s*ä|inkl|ca|bzw|evtl|ggf|etc|usw|dr|prof|"
    r"nr|str|tel|vs|e\.?\s*g|i\.?\s*e|mr|mrs|ms)|(?:^|\s)[a-zäöüß])$"
)
_ORDINAL_MONTH_FOLLOW_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)^(?:januar|january|februar|february|märz|maerz|march|april|mai|may|"
    r"juni|june|juli|july|august|september|oktober|october|november|dezember|december)\b"
)
_SENTENCE_BOUNDARY_RE: Final[re.Pattern[str]] = re.compile(
    r"([.!?])(?:\s*(?:\[FACT-\d+\])+)?\s+(?=[A-ZÄÖÜa-zäöüß0-9\"„\[])"
)


def _split_sentences(text: str) -> list[str]:
    """Split a paragraph into non-empty sentences keeping trailing [FACT-n] and abbreviations intact."""
    norm = normalize_text(text)
    if not norm:
        return []
    parts: list[str] = []
    start = 0
    for m in _SENTENCE_BOUNDARY_RE.finditer(norm):
        punct = m.group(1)
        if punct == ".":
            prefix = norm[max(0, m.start() - 14) : m.start()]
            tail = norm[m.end() : m.end() + 20]
            if _SENTENCE_SPLIT_ABBREV_RE.search(prefix):
                continue
            if re.search(r"\b\d{1,2}$", prefix) and _ORDINAL_MONTH_FOLLOW_RE.match(tail):
                continue
        piece = norm[start : m.end()].strip()
        if piece:
            parts.append(piece)
        start = m.end()
    tail_piece = norm[start:].strip()
    if tail_piece:
        parts.append(tail_piece)
    return parts


_DATE_DMY_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:(?P<day>0?[1-9]|[12]\d|3[01])\.)?(?P<month>0?[1-9]|1[0-2])\.(?P<year>(?:19|20)\d{2})\b"
)
_ACAD_YEAR_SPAN_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?P<y1>(?:19|20)\d{2})/(?P<y2>(?:19|20)?\d{2})\b"
)
_MONTH_YEAR_NAME_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)\b(?P<mname>januar|january|februar|february|märz|maerz|march|april|mai|may|"
    r"juni|june|juli|july|august|september|oktober|october|november|dezember|december)"
    r"\s+(?P<year>(?:19|20)\d{2})\b"
)
_MONTH_TO_NUM: Final[dict[str, str]] = {
    "januar": "01", "january": "01",
    "februar": "02", "february": "02",
    "märz": "03", "maerz": "03", "march": "03",
    "april": "04",
    "mai": "05", "may": "05",
    "juni": "06", "june": "06",
    "juli": "07", "july": "07",
    "august": "08",
    "september": "09",
    "oktober": "10", "october": "10",
    "november": "11",
    "dezember": "12", "december": "12",
}


def _extract_numeric_tokens(text: str) -> set[str]:
    """Extract normalized numeric tokens (excluding [FACT-n] IDs), decomposing calendar dates cleanly."""
    no_tags = _FACT_TAG_RE.sub(" ", text)
    tokens: set[str] = set()
    for m in _NUMBER_RE.finditer(no_tags):
        raw = m.group(0)
        tokens.add(raw.replace(",", "."))
    for dm in _DATE_DMY_RE.finditer(no_tags):
        tokens.add(dm.group("year"))
        mm = dm.group("month").zfill(2)
        tokens.add(mm)
        tokens.add(str(int(mm)))
        if dm.group("day"):
            dd = dm.group("day").zfill(2)
            tokens.add(dd)
            tokens.add(str(int(dd)))
    for sm in _ACAD_YEAR_SPAN_RE.finditer(no_tags):
        y1 = sm.group("y1")
        y2 = sm.group("y2")
        tokens.add(y1)
        tokens.add(f"{y1[:2]}{y2}" if len(y2) == 2 else y2)
    for mm_match in _MONTH_YEAR_NAME_RE.finditer(no_tags):
        mnum = _MONTH_TO_NUM.get(mm_match.group("mname").lower())
        if mnum:
            tokens.add(mnum)
            tokens.add(str(int(mnum)))
            tokens.add(f"{mnum}.{mm_match.group('year')}")
    return tokens


def _content_words(text: str) -> set[str]:
    """Extract lowercase content tokens (including hyphen/slash sub-terms) for lexical overlap."""
    no_tags = _FACT_TAG_RE.sub(" ", text)
    words: set[str] = set()
    for m in _WORD_RE.finditer(no_tags):
        w = m.group(0).lower().strip(".,;:!?\"'()„“")
        if len(w) >= 3 and w not in _STOPWORDS:
            words.add(w)
        if "-" in w or "/" in w:
            for part in re.split(r"[-/]+", w):
                p = part.strip(".,;:!?\"'()„“")
                if len(p) >= 3 and p not in _STOPWORDS:
                    words.add(p)
    return words


def _render_section_text(
    template_block: str,
    slots: dict[str, str],
    *,
    strip_citations: bool,
    extra_vars: dict[str, str] | None = None,
) -> str:
    rendered = template_block
    for key, val in slots.items():
        replacement = strip_fact_tags(val) if strip_citations else normalize_text(val)
        rendered = rendered.replace(f"{{{{{key}}}}}", replacement)
    for key, val in (extra_vars or {}).items():
        rendered = rendered.replace(f"{{{{{key}}}}}", normalize_text(val))
    return rendered


def _anchor_phrases(template_block: str) -> list[str]:
    """Extract fixed anchor text segments surrounding {{placeholders}}."""
    parts = re.split(r"\{\{[^}]+\}\}", template_block)
    return [normalize_text(p) for p in parts if normalize_text(p)]


def _wrapped_line_count(text: str, width: int) -> int:
    norm = normalize_text(text)
    if not norm:
        return 0
    return max(
        1,
        len(textwrap.wrap(norm, width=width, break_long_words=False, break_on_hyphens=False)),
    )


def _estimate_rendered_lines(
    body_paragraphs: list[str],
    *,
    subject_line: str = "",
    reference_line: str = "",
) -> int:
    body_lines = sum(_wrapped_line_count(p, CHARS_PER_A4_LINE) for p in body_paragraphs if p)
    extra_header_lines = 0
    if subject_line:
        extra_header_lines += max(0, _wrapped_line_count(subject_line, CHARS_PER_SUBJECT_LINE) - 1)
    if reference_line:
        extra_header_lines += max(0, _wrapped_line_count(reference_line, CHARS_PER_A4_LINE) - 1)
    return FIXED_STRUCTURAL_LINES + extra_header_lines + body_lines


def _validate_section_lock(
    draft: dict[str, Any],
    slots: dict[str, str],
    lang: str,
    spec: TemplateSpec,
    violations: list[GateViolation],
) -> dict[str, str]:
    """Check Category 1: exact section order and locked anchor text."""
    layout = spec.layouts[lang]

    # Validate explicit section_order if caller supplies section headings/order.
    supplied_order = draft.get("section_order")
    if supplied_order is not None and tuple(supplied_order) != spec.section_order:
        violations.append(
            GateViolation(
                category="section_order_lock",
                slot="document",
                message=(
                    f"Section order {tuple(supplied_order)!r} does not match locked "
                    f"order {spec.section_order!r}"
                ),
            )
        )

    # Validate markdown heading structure if caller supplies rendered markdown sections.
    supplied_sections = draft.get("sections")
    if supplied_sections is not None:
        if not isinstance(supplied_sections, dict):
            violations.append(
                GateViolation(
                    category="section_order_lock",
                    slot="document",
                    message="'sections' must be an ordered mapping of section_name -> text",
                )
            )
        else:
            if tuple(supplied_sections.keys()) != spec.section_order:
                violations.append(
                    GateViolation(
                        category="section_order_lock",
                        slot="document",
                        message=(
                            f"Section keys {tuple(supplied_sections.keys())!r} violate "
                            f"locked template order {spec.section_order!r}"
                        ),
                    )
                )
            for sec_name, tmpl_block in layout.items():
                sec_text = normalize_text(str(supplied_sections.get(sec_name, "")))
                for anchor in _anchor_phrases(tmpl_block):
                    if anchor not in sec_text:
                        violations.append(
                            GateViolation(
                                category="section_order_lock",
                                slot=sec_name,
                                message=f"Missing or modified locked anchor text: {anchor!r}",
                            )
                        )

    extra_vars = {
        "candidate_name": str(draft.get("candidate_name") or "Candidate Name"),
        "sender_city": str(draft.get("sender_city") or ""),
    }
    return {
        sec_name: _render_section_text(
            tmpl_block, slots, strip_citations=True, extra_vars=extra_vars
        )
        for sec_name, tmpl_block in layout.items()
    }


def validate_draft(
    draft: dict[str, Any],
    *,
    facts_by_id: dict[str, dict[str, Any]],
    template_spec: TemplateSpec,
) -> dict[str, Any]:
    """Run Gate 1 deterministic validation across all 8 checkDraft categories + checkStyle."""
    violations: list[GateViolation] = []

    lang = str(draft.get("language") or draft.get("lang") or "de").strip().lower()
    if lang not in template_spec.layouts:
        violations.append(
            GateViolation(
                category="language_or_pii_violation",
                slot="lang",
                message=f"Unsupported language {lang!r}; expected 'de' or 'en'",
            )
        )
        lang = "de"

    raw_slots = draft.get("slots", {})
    if not isinstance(raw_slots, dict):
        raise ValueError("draft['slots'] must be a dict")

    slots: dict[str, str] = {}
    for key in REQUIRED_PLACEHOLDERS:
        val = raw_slots.get(key)
        if val is None or not normalize_text(str(val)):
            violations.append(
                GateViolation(
                    category="unresolved_placeholders",
                    slot=key,
                    message=f"Missing or empty required slot {{{{{key}}}}}",
                )
            )
            slots[key] = ""
        else:
            slots[key] = normalize_text(str(val))

    # Category 1: Heading / section order + anchor lock
    rendered_sections = _validate_section_lock(
        draft, slots, lang, template_spec, violations
    )

    # Category 2: Unresolved {{...}} or [[...]] / stray [...] brackets
    for key, val in slots.items():
        if _UNRESOLVED_MUSTACHE_RE.search(val):
            violations.append(
                GateViolation(
                    category="unresolved_placeholders",
                    slot=key,
                    message=f"Unresolved mustache placeholder found in {key}",
                )
            )
        if _UNRESOLVED_BRACKET_RE.search(val):
            violations.append(
                GateViolation(
                    category="unresolved_placeholders",
                    slot=key,
                    message=f"Unresolved bracket placeholder found in {key}",
                )
            )

    # Allowed context tokens (target company, role title, and student 20h anchor)
    allowed_context_words = _content_words(
        f"{slots.get('company_name', '')} {slots.get('department_name', '')} "
        f"{slots.get('job_title', '')} {slots.get('city', '')}"
    )

    # Categories 3, 4, 5, 6: Citation presence, valid/confirmed IDs, numeric match, grounding
    for slot in ALL_BODY_SLOTS:
        text = slots.get(slot, "")
        if not text:
            continue
        sentences = _split_sentences(text)
        for sent in sentences:
            cited_ids = [f"FACT-{n}" for n in _FACT_TAG_RE.findall(sent)]
            sent_nums = _extract_numeric_tokens(sent)

            # Closing CTA may have a pure invitation sentence if it contains no numbers/factual claim;
            # all other body slots require [FACT-n] on every sentence.
            is_cta_only = (
                slot == "closing_availability_and_cta"
                and not cited_ids
                and not sent_nums
                and not _has_cv_claim_markers(sent)
            )
            if not cited_ids and not is_cta_only:
                violations.append(
                    GateViolation(
                        category="missing_fact_citations",
                        slot=slot,
                        message=f"Factual sentence missing [FACT-n] citation: {sent!r}",
                    )
                )
                if sent_nums:
                    violations.append(
                        GateViolation(
                            category="unsupported_numeric_claim",
                            slot=slot,
                            message=(
                                f"Uncited numeric value(s) {sorted(sent_nums)} in {slot}: {sent!r}"
                            ),
                        )
                    )
                continue

            if not cited_ids:
                continue

            cited_texts: list[str] = []
            for fid in cited_ids:
                fact_rec = facts_by_id.get(fid)
                if fact_rec is None:
                    violations.append(
                        GateViolation(
                            category="invalid_or_unconfirmed_fact_id",
                            slot=slot,
                            message=f"Nonexistent citation [{fid}] in {slot}",
                        )
                    )
                elif not bool(fact_rec.get("confirmed", False)):
                    violations.append(
                        GateViolation(
                            category="invalid_or_unconfirmed_fact_id",
                            slot=slot,
                            message=f"Unconfirmed citation [{fid}] in {slot}",
                        )
                    )
                else:
                    cited_texts.append(str(fact_rec["text"]))

            if not cited_texts:
                continue

            joined_facts = " ".join(cited_texts)
            fact_nums = _extract_numeric_tokens(joined_facts)
            missing_nums = sent_nums - fact_nums
            if missing_nums:
                violations.append(
                    GateViolation(
                        category="unsupported_numeric_claim",
                        slot=slot,
                        message=(
                            f"Numeric value(s) {sorted(missing_nums)} in {slot} not found in "
                            f"cited facts {cited_ids}: {sent!r}"
                        ),
                    )
                )

            sent_words = _content_words(sent) - allowed_context_words
            fact_words = _content_words(joined_facts)
            if sent_words and not _has_grounding_overlap(sent_words, fact_words):
                violations.append(
                    GateViolation(
                        category="ungrounded_entity_or_employer_claim",
                        slot=slot,
                        message=(
                            f"Sentence has insufficient grounded overlap with cited {cited_ids}: {sent!r}"
                        ),
                    )
                )

    # Category 7: Unrequested salary mention
    job_meta = draft.get("job") if isinstance(draft.get("job"), dict) else {}
    salary_requested = bool(draft.get("salary_requested", job_meta.get("salary_requested", False)))
    if not salary_requested:
        for slot in ALL_BODY_SLOTS:
            text = slots.get(slot, "")
            if any(pat.search(text) for pat in SALARY_PATTERNS):
                violations.append(
                    GateViolation(
                        category="unrequested_salary_mention",
                        slot=slot,
                        message=f"Unrequested salary mention detected in {slot}",
                    )
                )

    # Category 8: Language consistency & PII scrub check in dynamic body slots
    for slot in ALL_BODY_SLOTS:
        val = slots.get(slot, "")
        if val and scrub_contact_pii(val) != val:
            violations.append(
                GateViolation(
                    category="language_or_pii_violation",
                    slot=slot,
                    message=f"Personal contact PII detected in dynamic slot {slot}",
                )
            )
    if lang == "de":
        for en_anchor in ("Application for", "Sincerely,", "Attachments"):
            if any(en_anchor in s for s in rendered_sections.values()):
                violations.append(
                    GateViolation(
                        category="language_or_pii_violation",
                        slot="lang",
                        message="English template text mixed into German letter",
                    )
                )
    else:
        for de_anchor in ("Bewerbung als", "Mit freundlichen Grüßen", "Anlagen"):
            if any(de_anchor in s for s in rendered_sections.values()):
                violations.append(
                    GateViolation(
                        category="language_or_pii_violation",
                        slot="lang",
                        message="German template text mixed into English letter",
                    )
                )

    # checkStyle 1: Banned hedging words
    for slot in ALL_BODY_SLOTS:
        clean_slot = strip_fact_tags(slots.get(slot, "")).lower()
        for word in BANNED_HEDGING_DE:
            if re.search(rf"\b{re.escape(word)}\b", clean_slot):
                violations.append(
                    GateViolation(
                        category="banned_hedging_word",
                        slot=slot,
                        message=f"Forbidden German subjunctive/hedging word {word!r} in {slot}",
                    )
                )
        if lang == "en":
            for phrase in BANNED_HEDGING_EN:
                if re.search(rf"\b{re.escape(phrase)}\b", clean_slot):
                    violations.append(
                        GateViolation(
                            category="banned_hedging_word",
                            slot=slot,
                            message=f"Forbidden English hedging phrase {phrase!r} in {slot}",
                        )
                    )

    # checkStyle 2: Banned AI clichés
    for slot in ALL_BODY_SLOTS:
        clean_slot = strip_fact_tags(slots.get(slot, "")).lower()
        for phrase in BANNED_CLICHES:
            if phrase in clean_slot:
                violations.append(
                    GateViolation(
                        category="ai_cliche_phrase",
                        slot=slot,
                        message=f"Forbidden AI cliché {phrase!r} in {slot}",
                    )
                )

    # checkStyle 3: Strict 1-page budget (per-slot cap, total chars <= 2100, body words <= 300, est lines <= 49)
    for slot, cap in SLOT_CHAR_CAPS.items():
        clean_len = len(strip_fact_tags(slots.get(slot, "")))
        if clean_len > cap:
            violations.append(
                GateViolation(
                    category="exceeds_one_page",
                    slot=slot,
                    message=f"Slot {slot} length {clean_len} chars exceeds cap {cap}",
                )
            )

    rendered_clean_sections = [
        normalize_text(_SIG_MARKER_RE.sub("", rendered_sections[s]))
        for s in template_spec.section_order
    ]
    full_clean_text = "\n".join(s for s in rendered_clean_sections if s)
    total_chars = len(full_clean_text)

    body_sections = (
        "opening_and_academic_status",
        "academic_foundation_and_skill_bridge",
        "practical_experience",
        "company_fit_and_value",
        "availability_and_closing_cta",
    )
    body_paragraphs = [rendered_sections[s] for s in body_sections]
    body_words = sum(len(p.split()) for p in body_paragraphs)
    subject_prefix = "Bewerbung als " if lang == "de" else "Application for "
    est_lines = _estimate_rendered_lines(
        body_paragraphs,
        subject_line=f"{subject_prefix}{strip_fact_tags(slots.get('job_title', ''))}",
        reference_line=strip_fact_tags(slots.get("reference_and_source_line", "")),
    )

    if total_chars > MAX_TOTAL_CHARS:
        violations.append(
            GateViolation(
                category="exceeds_one_page",
                slot="document",
                message=f"Total character count {total_chars} exceeds 1-page cap {MAX_TOTAL_CHARS}",
            )
        )
    if body_words > MAX_BODY_WORDS:
        violations.append(
            GateViolation(
                category="exceeds_one_page",
                slot="document",
                message=f"Body word count {body_words} exceeds 1-page cap {MAX_BODY_WORDS}",
            )
        )
    if est_lines > MAX_ESTIMATED_LINES:
        violations.append(
            GateViolation(
                category="exceeds_one_page",
                slot="document",
                message=f"Estimated rendered lines {est_lines} exceeds 1-page cap {MAX_ESTIMATED_LINES}",
            )
        )

    return {
        "passed": len(violations) == 0,
        "violation_count": len(violations),
        "violations": [asdict(v) for v in violations],
        "metrics": {
            "lang": lang,
            "total_chars": total_chars,
            "body_words": body_words,
            "estimated_lines": est_lines,
            "max_pages": MAX_PAGES,
        },
    }


def _has_cv_claim_markers(sentence: str) -> bool:
    """Detect if a closing sentence makes an experience/skill claim needing [FACT-n]."""
    markers = (
        "erfahrung",
        "kenntnisse",
        "studium",
        "bachelor",
        "zertifikat",
        "projekt",
        "entwickl",
        "python",
        "c++",
        "java",
        "sql",
        "experience",
        "degree",
        "certified",
    )
    low = sentence.lower()
    return any(m in low for m in markers)


def _has_grounding_overlap(sent_words: set[str], fact_words: set[str]) -> bool:
    """Check token, 5-char stem, or compound substring overlap between sentence and cited facts."""
    if sent_words & fact_words:
        return True
    for sw in sent_words:
        if len(sw) < 5:
            continue
        stem = sw[:5]
        if any(
            fw.startswith(stem)
            or sw.startswith(fw[:5])
            or fw in sw
            or sw in fw
            for fw in fact_words
            if len(fw) >= 5
        ):
            return True
    return False


def build_parser() -> argparse.ArgumentParser:
    """Construct CLI parser for Gate 1 check_letter.py."""
    parser = argparse.ArgumentParser(
        description="Gate 1 deterministic validator for ŽYREN JobPilot cover letters."
    )
    parser.add_argument(
        "--draft",
        type=Path,
        required=True,
        help="Path to JSON draft payload containing 'lang', 'slots', and optional 'sections'.",
    )
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE_MD)
    parser.add_argument("--facts", type=Path, default=DEFAULT_FACTS_JSON)
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint; returns 0 on Gate 1 pass and 1 on any violation."""
    args = build_parser().parse_args(argv)
    spec = load_template_spec(args.template)
    facts_by_id = load_facts_map(args.facts)
    draft = json.loads(args.draft.read_text(encoding="utf-8"))
    report = validate_draft(draft, facts_by_id=facts_by_id, template_spec=spec)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
