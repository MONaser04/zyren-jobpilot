"""Deterministic text normalization, hashing, and contact PII scrubbing."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from typing import Final

# Zero-width and soft-hyphen characters that break substring quote matching.
_INVISIBLE_CHARS_RE: Final[re.Pattern[str]] = re.compile(
    r"[\xad\u200b\u200c\u200d\ufeff]"
)
_WHITESPACE_RE: Final[re.Pattern[str]] = re.compile(r"\s+", re.UNICODE)

# Contact PII patterns (emails, international/national phone numbers, street addresses).
_EMAIL_RE: Final[re.Pattern[str]] = re.compile(
    r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"
)
_LABELED_CONTACT_RE: Final[re.Pattern[str]] = re.compile(
    r"(?im)\b(?P<label>Anschrift|Adresse|Address|Street|Straße|Strasse|Wohnort|"
    r"Telefon(?:/WhatsApp)?|Tel\.?|Phone|Mobile?|WhatsApp|Handy|Fax|"
    r"Geburtsdatum(?:\s+und\s+-ort)?|Date\s+of\s+Birth|DOB)"
    r"\s*:\s*[^\n;|]+"
)
_INTL_PHONE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<!\w)\+\d{1,3}(?:[\s().\-]?\d){6,14}(?!\w)"
)
_NAT_PHONE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<!\w)(?:\(\s*0\d{1,4}\s*\)|0\d{2,4})[\s/\-]?\d{3,}(?:[\s/\-]?\d{2,}){1,3}(?!\w)"
)
_DE_ADDRESS_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)\b[A-ZÄÖÜ][A-Za-zÄÖÜäöüß\-]{2,}(?:straße|strasse|str\.|weg|allee|platz|gasse|ring|damm|ufer|chaussee)"
    r"\s+\d+[a-zA-Z]?(?:\s*[-/]\s*\d+[a-zA-Z]?)?"
    r"(?:\s*,?\s*\d{5}\s+[A-ZÄÖÜ][A-Za-zÄÖÜäöüß\-]+)?"
)
_CAMPUS_OR_APT_ADDRESS_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)(?:\bCampus\b[^,\n]{0,80},\s*)?"
    r"(?:(?:\b(?:App\.|Apt\.|Zi\.)\s*|\b(?:Apartment|Suite|Zimmer|Haus|Building)\s+)"
    r"[A-Za-z]{0,2}\d+[A-Za-z0-9.\-]*)"
    r"(?:\s*,?\s*\d{5}\s+[A-ZÄÖÜ][A-Za-zÄÖÜäöüß\-]+)?"
)
_PLZ_CITY_RE: Final[re.Pattern[str]] = re.compile(
    r"\b\d{5}\s+[A-ZÄÖÜ][A-Za-zÄÖÜäöüß\-]{2,}\b"
)
_EN_ADDRESS_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)\b\d{1,5}\s+[A-Za-z0-9.\- ]{2,40}\s+"
    r"(?:Street|St\.|Avenue|Ave\.|Road|Rd\.|Boulevard|Blvd\.|Lane|Ln\.|Drive|Dr\.|Way|Court|Ct\.|"
    r"Terrace|Ter\.|Place|Pl\.|Circle|Cir\.|Parkway|Pkwy\.|Square|Sq\.|Trail|Loop)\b"
    r"(?:\s*,?\s*(?:Apt\.?|Suite|Unit)\s*[A-Za-z0-9\-]+)?"
)


def normalize_text(text: str) -> str:
    """Strip soft hyphens/zero-width chars, normalize Unicode NFC, and collapse whitespace."""
    if not text:
        return ""
    cleaned = unicodedata.normalize("NFC", text)
    cleaned = _INVISIBLE_CHARS_RE.sub("", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def _replace_labeled_contact(match: re.Match[str]) -> str:
    label = match.group("label")
    low = label.lower()
    if any(k in low for k in ("anschrift", "adresse", "address", "street", "straße", "strasse", "wohnort")):
        tag = "[REDACTED_ADDRESS]"
    elif any(k in low for k in ("geburt", "birth", "dob")):
        tag = "[REDACTED_DOB]"
    else:
        tag = "[REDACTED_PHONE]"
    return f"{label}: {tag}"


def scrub_contact_pii(text: str) -> str:
    """Deterministically redact emails, phone numbers, and street addresses."""
    if not text:
        return ""
    scrubbed = _EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    scrubbed = _LABELED_CONTACT_RE.sub(_replace_labeled_contact, scrubbed)
    scrubbed = _INTL_PHONE_RE.sub("[REDACTED_PHONE]", scrubbed)
    scrubbed = _NAT_PHONE_RE.sub("[REDACTED_PHONE]", scrubbed)
    scrubbed = _DE_ADDRESS_RE.sub("[REDACTED_ADDRESS]", scrubbed)
    scrubbed = _CAMPUS_OR_APT_ADDRESS_RE.sub("[REDACTED_ADDRESS]", scrubbed)
    scrubbed = _EN_ADDRESS_RE.sub("[REDACTED_ADDRESS]", scrubbed)
    scrubbed = _PLZ_CITY_RE.sub("[REDACTED_POSTAL_CITY]", scrubbed)
    return normalize_text(scrubbed)


def normalized_hash(text: str) -> str:
    """Compute a deterministic SHA-256 hex digest over normalized text."""
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()
