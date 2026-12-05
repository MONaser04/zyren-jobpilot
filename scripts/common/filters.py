"""Deterministic Stage 0 hard pre-filters (config-driven employment, location, degree/student, CEFR)."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Final, Sequence

from .textnorm import normalize_text

FILTER_VERSION: Final[str] = "stage0:v3"

# ---------------------------------------------------------------------------
# Negation & context guards
# ---------------------------------------------------------------------------

_PRECEDING_NEGATION_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)\b(?:kein|keine|keinen|keiner|keines|nicht|ohne|not|no|without)\b"
)

# ---------------------------------------------------------------------------
# Employment patterns
# ---------------------------------------------------------------------------

_DEFAULT_PRIORITY_1_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"(?i)\bmini[\s-]*job(?:basis)?\b"),
    re.compile(r"(?i)\bgeringfügig(?:e[rn]?)?\s+(?:beschäftigung|entlohnt|job)\b"),
    re.compile(r"(?i)\b(?:520|538|556)[\s-]*(?:€|eur|euro)[\s-]*(?:job|basis)\b"),
    re.compile(r"(?i)\bhiwi\b"),
    re.compile(r"(?i)\b(?:studentische|wissenschaftliche)[rn]?\s+hilfskraft\b"),
    re.compile(r"(?i)\bstudent\s+research\s+assistant\b"),
)

_DEFAULT_PRIORITY_2_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"(?i)\bwerkstudent(?:in|en|enstelle|entätigkeit|enjob)?\b"),
    re.compile(r"(?i)\bworking\s+student\b"),
    re.compile(r"(?i)\bstudent\s+(?:assistant|trainee|helper|worker)\b"),
    re.compile(r"(?i)\bstudentische[rn]?\s+(?:mitarbeit(?:er|ende)?|aushilfe|kraft)\b"),
    re.compile(r"(?i)\bteilzeit\b"),
    re.compile(r"(?i)\bpart[\s-]*time\b"),
    re.compile(
        r"(?i)\b(?:bis\s+zu\s+|max\.?\s*|up\s+to\s+)?(?:[5-9]|1[0-9]|20)\s*"
        r"(?:h|std\.?|stunden|hours)\s*(?:/|pro|per)?\s*(?:woche|week|kw)\b"
    ),
)

_DEFAULT_FORBIDDEN_RE: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"(?i)\bfreelance(?:r|rs|ing)?\b"),
    re.compile(r"(?i)\bfreiberuflich(?:e|er|es|en)?\b"),
    re.compile(r"(?i)\bb2b[\s-]*(?:contract|basis|position|role|verhältnis)\b"),
    re.compile(r"(?i)\bhonorar(?:basis|kraft|vertrag)\b"),
    re.compile(r"(?i)\bindependent\s+contractor\b"),
    re.compile(
        r"(?i)(?:auf\s+selbstst(?:ä|ae)ndiger\s+basis|"
        r"(?:anstellung|vertrag|tätigkeit|basis)\s*[:/\-]?\s*selbstst(?:ä|ae)ndig|"
        r"selbstst(?:ä|ae)ndig(?:e|er|es|en)?\s*(?:mitarbeiter|berater|tätigkeit|basis|vertrag)|"
        r"gewerbeschein)"
    ),
)

_FULLTIME_RE: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"(?i)\bvollzeit\b"),
    re.compile(r"(?i)\bfull[\s-]*time\b"),
    re.compile(r"(?i)\b(?:3[89](?:[.,]5)?|40)\s*(?:h|std\.?|stunden|hours)\s*(?:/|pro|per)?\s*(?:woche|week)\b"),
    re.compile(r"(?i)\bkeine\s+teilzeit\b"),
    re.compile(r"(?i)\bno\s+part[\s-]*time\b"),
    re.compile(r"(?i)\bnur\s+vollzeit\b"),
    re.compile(r"(?i)\bfull[\s-]*time\s+only\b"),
)

_NO_PART_TIME_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)(?:\bkeine\s+teilzeit\b|\bno\s+part[\s-]*time\b|\bnur\s+vollzeit\b|\bfull[\s-]*time\s+only\b)"
)

_STUDENT_OR_ENTRY_TITLE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)(?:\bwerkstudent(?:in|en)?\b|\bworking\s+student\b|\bstudent(?:en|ische[rns]?)?\b|"
    r"\bhiwi\b|\bminijob\b|\bmini[\s-]*job\b|\bpart[\s-]*time\b|\bteilzeit\b|"
    r"\bintern(?:ship)?\b|\bpraktik(?:ant(?:in|en)?|um)\b|\baushilfe\b|\btrainee\b|"
    r"\bauszubildende[rn]?\b|\bapprentice\b)"
)

_NON_STUDENT_SENIORITY_TITLE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)(?:\bsenior\b|\bsr\.?(?=\s|$|,|/|\))|\bstaff\b|\bprincipal\b|\bdirector\b|"
    r"\bvp\b|\bvice\s+president\b|\bhead\s+of\b|\bchief\b|"
    r"\b(?:ceo|cto|cfo|coo|cpo|cmo|cio|ciso|cro)\b|"
    r"\baccount\s+executive\b|\bsolutions?\s+architect\b|\benterprise\s+architect\b|\barchitect\b|"
    r"\bmanager\b|\bteam\s*lead(?:er)?\b|\btech(?:nical)?\s+lead\b|"
    r"\b(?:team|abteilungs|bereichs|projekt)leiter(?:in)?\b|\bgeschäftsführer(?:in)?\b)"
)

_META_DESC_LINE_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:Location|Employment|Title|Company|Skills)\s*:\s*.*$",
    re.IGNORECASE,
)


def _has_substantive_description(title: str, location: str, description: str) -> bool:
    """Return True when description contains real prose beyond title/location metadata stubs."""
    prose_lines: list[str] = []
    for raw_line in description.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _META_DESC_LINE_RE.match(line) and len(line) < 120:
            continue
        prose_lines.append(line)
    prose = " ".join(prose_lines).strip()
    if len(prose) < 35:
        return False
    lowered_prose = prose.lower()
    title_only = title.strip().lower()
    loc_only = location.strip().lower()
    trivial_echoes = {
        title_only,
        f"{title_only} ({loc_only})",
        f"{title_only} - {loc_only}",
        f"{title_only}, {loc_only}",
    }
    return lowered_prose not in trivial_echoes


# ---------------------------------------------------------------------------
# Location patterns
# ---------------------------------------------------------------------------

_HYBRID_OR_ONSITE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)(?:\bhybrid\b|\bon[\s-]*site\b|\bpräsenz\b|\bvor\s+ort\b|\bin[\s-]*office\b|"
    r"\bdays?\s*(?:/|per)\s*week\s+in\s+(?:the\s+)?office\b|\btage\s+im\s+büro\b)"
)

_REMOTE_SIGNAL_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)(?:\b100%\s*remote\b|\bfull(?:y)?[\s-]*remote\b|\bremote\b|"
    r"\bhome[\s-]*office\b|\bmobiles\s+arbeiten\b|\btelecommute\b)"
)

_FULL_REMOTE_EXPLICIT_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)\b(?:100\s*%\s*remote|full(?:y)?[\s-]*remote|komplett\s+remote|rein\s+remote|"
    r"remote\s*only|remote[\s\-/(]+de(?:utschland)?|100\s*%\s*homeoffice)\b"
)

_OPTIONAL_ONSITE_CLAUSE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)\b(?:optional\w*|gelegentlich\w*|sporadisch\w*|"
    r"einmal\s+(?:im\s+jahr|jährlich|pro\s+jahr|im\s+monat|monatlich)|"
    r"team[-\s]*event\w*|team[-\s]*treffen|retreat\w*|offsite\w*|nach\s+absprache|auf\s+wunsch)\b"
)

_COMMON_COUNTRY_MARKERS: Final[tuple[str, ...]] = (
    "us", "usa", "u.s.", "united states", "canada", "uk", "united kingdom",
    "germany", "deutschland", "austria", "österreich", "switzerland", "schweiz",
    "france", "spain", "poland", "india", "brazil", "worldwide", "global",
    "north america", "latam", "apac", "emea",
)

# ---------------------------------------------------------------------------
# Student status & degree patterns (activated only when configured in settings)
# ---------------------------------------------------------------------------

_FACHSTUDIUM_EXCLUDE_RE: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(
        r"(?i)\bordentlich(?:e[rn]?)?\s+immatrikuliert\w*\s+studierend\w*\s+"
        r"(?:eines\s+fachstudiums|in\s+einem\s+fachstudium)\b"
    ),
    re.compile(r"(?i)\bfachstudium\b"),
    re.compile(
        r"(?i)(?:sprachkurs(?:e|en)?|studienvorbereitend\w*|vorbereitungsstud\w*|studienkolleg)"
        r"[^\n.;]{0,45}(?:nicht\s+(?:möglich|zulässig|berechtigt|ausreichend)|ausgeschlossen|not\s+eligible|excluded)"
    ),
    re.compile(
        r"(?i)\bkein(?:e|en)?\s+(?:reinen\s+)?(?:sprachkurs(?:e|teilnehmer)?|studienvorbereitend\w*|studienkolleg)\b"
    ),
    re.compile(r"(?i)\b(?:ab|mindestens|min\.?)\s*(?:dem\s+)?[2-9]\.\s*fachsemester\b"),
    re.compile(
        r"(?i)\blanguage\s+course(?:s)?\s+(?:are\s+)?(?:not\s+eligible|excluded)\b"
    ),
)

_FACHSTUDIUM_ALLOW_OVERRIDE_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)(?:auch|inklusive|inkl\.?|einschließlich|including)\s+"
    r"(?:studienvorbereitend\w*|sprachkurs\w*|preparatory)"
)

_DEFAULT_EXCLUDED_DEGREE_RE: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(
        r"(?i)\babgeschlossen(?:es|e|en|er)?\s+(?:hochschul|fachhochschul|bachelor|master)?[-\s]*studium\s+"
        r"(?:der|des|in|im\s+bereich)?\s*(?:informatik|wirtschaftsinformatik|medieninformatik|"
        r"computer\s+science|data\s+science|software\s+engineering|mathematik|physik|"
        r"elektrotechnik|ingenieurwesen|mint|it)\b"
    ),
    re.compile(r"(?i)\babgeschlossenes\s+(?:informatik|mint|it)[-\s]*studium\b"),
    re.compile(
        r"(?i)\b(?:completed|finished|required)\s+(?:bachelor|master|university)?(?:'s|s)?\s*degree\s+"
        r"in\s+(?:computer\s+science|software\s+engineering|information\s+technology|data\s+science|"
        r"engineering|mathematics|physics|stem)\b"
    ),
    re.compile(
        r"(?i)\b(?:bachelor|master)(?:'s|s)?\s+(?:degree|abschluss)\s+"
        r"in\s+(?:informatik|computer\s+science|mint|stem)\s+"
        r"(?:erforderlich|vorausgesetzt|zwingend|required|mandatory)\b"
    ),
)

# ---------------------------------------------------------------------------
# Language ceiling (config-driven CEFR limit)
# ---------------------------------------------------------------------------

_CEFR_LEVEL_ORDER: Final[dict[str, int]] = {
    "A1": 1,
    "A2": 2,
    "B1": 3,
    "B2": 4,
    "C1": 5,
    "C2": 6,
}

_DRIVING_C1_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)\b(?:führerschein|fahrerlaubnis|klasse)\b[^\n.;]{0,20}\bc1\b"
)

# ---------------------------------------------------------------------------
# Expiry / Closure detection
# ---------------------------------------------------------------------------

_HEADING_CLOSURE_PHRASES: Final[tuple[str, ...]] = (
    "stelle bereits besetzt",
    "stelle ist besetzt",
    "bewerbungsfrist abgelaufen",
    "nicht mehr verfügbar",
    "nicht mehr aktuell",
    "position filled",
    "position closed",
    "job closed",
    "job is closed",
    "no longer accepting applications",
    "this job is no longer available",
    "application deadline passed",
    "expired",
)


@dataclass(frozen=True, slots=True)
class PrefilterResult:
    """Deterministic Stage 0 eligibility & priority verdict."""

    passed: bool
    verdict: str  # "ELIGIBLE" or "INELIGIBLE"
    priority_tier: int  # 1 (priority1), 2 (priority2), 3 (other allowed), 0 (excluded)
    employment_kind: str
    location_mode: str  # "onsite_allowed", "remote_allowed", "onsite_general", "remote_general", "excluded"
    exclusion_reasons: tuple[str, ...]
    disqualifier_quote: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _match_non_negated(
    patterns: Sequence[re.Pattern[str]], text: str
) -> re.Match[str] | None:
    """Return first regex match not preceded by a negation token within 28 chars."""
    for pat in patterns:
        for m in pat.finditer(text):
            ctx = text[max(0, m.start() - 28) : m.start()]
            if not _PRECEDING_NEGATION_RE.search(ctx):
                return m
    return None


def is_valid_through_expired(
    valid_through: str | None, *, now: datetime | None = None
) -> bool:
    """Return True iff schema.org JobPosting.validThrough is in the past."""
    if not valid_through or not valid_through.strip():
        return False
    raw = valid_through.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    ref_now = now or datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)
    try:
        dt = datetime.fromisoformat(raw)
        if dt.tzinfo is None:
            if len(valid_through.strip()) <= 10:
                dt = dt.replace(hour=23, minute=59, second=59, tzinfo=timezone.utc)
            else:
                dt = dt.replace(tzinfo=timezone.utc)
        return dt < ref_now
    except ValueError:
        for fmt in ("%Y-%m-%d", "%d.%m.%Y"):
            try:
                dt = datetime.strptime(valid_through.strip(), fmt).replace(
                    hour=23, minute=59, second=59, tzinfo=timezone.utc
                )
                return dt < ref_now
            except ValueError:
                continue
        return False


def has_heading_closure_phrase(primary_heading: str) -> str | None:
    """Check primary H1/H2/title heading for explicit closure phrases."""
    norm = normalize_text(primary_heading).lower()
    if not norm:
        return None
    for phrase in _HEADING_CLOSURE_PHRASES:
        if phrase in norm:
            return phrase
    return None


def _compile_terms_patterns(terms: Sequence[str]) -> tuple[re.Pattern[str], ...]:
    patterns: list[re.Pattern[str]] = []
    for raw in terms:
        clean = normalize_text(str(raw or ""))
        if not clean:
            continue
        patterns.append(re.compile(rf"(?i)(?<!\w){re.escape(clean)}(?!\w)"))
    return tuple(patterns)


def _classify_employment(
    title: str,
    employment_type: str,
    description: str,
    *,
    emp_cfg: dict[str, Any],
) -> tuple[int, str, str | None, str | None]:
    """Return (priority_tier, kind, exclusion_reason, quote) honoring settings.filters.employment."""
    combined = normalize_text(f"{title} | {employment_type} | {description}")
    header = normalize_text(f"{title} | {employment_type}")

    # 1. Forbidden employment types (only when non-empty in config, or default if key absent).
    if "forbidden" in emp_cfg:
        forbidden_list = [str(x) for x in (emp_cfg.get("forbidden") or []) if str(x).strip()]
        forbidden_pats = _compile_terms_patterns(forbidden_list)
    else:
        forbidden_pats = _DEFAULT_FORBIDDEN_RE

    if forbidden_pats:
        m_forbidden = _match_non_negated(forbidden_pats, combined)
        if m_forbidden is None and "forbidden" not in emp_cfg and re.search(r"(?i)\bselbstst(?:ä|ae)ndig\b", header):
            m_forbidden = re.search(r"(?i)\bselbstst(?:ä|ae)ndig\b", header)
        if m_forbidden is not None:
            return 0, "forbidden", "excluded_freelance", m_forbidden.group(0)

    # 2. Priority 1 & Priority 2 patterns (from config if provided, else generic defaults).
    p1_terms = [str(x) for x in (emp_cfg.get("priority1") or []) if str(x).strip()]
    p2_terms = [str(x) for x in (emp_cfg.get("priority2") or []) if str(x).strip()]
    p1_pats = _compile_terms_patterns(p1_terms) if p1_terms else _DEFAULT_PRIORITY_1_PATTERNS
    p2_pats = _compile_terms_patterns(p2_terms) if p2_terms else _DEFAULT_PRIORITY_2_PATTERNS

    p1_match = _match_non_negated(p1_pats, combined) if p1_pats else None
    p2_match = _match_non_negated(p2_pats, combined) if p2_pats else None

    exclude_fulltime = bool(emp_cfg.get("excludeFulltimeUnlessStudentOrPartTime", False))
    if exclude_fulltime:
        no_pt = _NO_PART_TIME_RE.search(combined)
        ft_match = _match_non_negated(_FULLTIME_RE, combined)
        if no_pt is not None and p1_match is None:
            return 0, "fulltime_only", "excluded_fulltime_only", no_pt.group(0)

    if p1_match is not None:
        return 1, p1_match.group(0).lower(), None, None
    if p2_match is not None:
        return 2, p2_match.group(0).lower(), None, None

    if exclude_fulltime:
        ft_match = _match_non_negated(_FULLTIME_RE, combined)
        if ft_match is not None:
            return 0, "fulltime_only", "excluded_fulltime_only", ft_match.group(0)
        if not _STUDENT_OR_ENTRY_TITLE_RE.search(title):
            senior_match = _NON_STUDENT_SENIORITY_TITLE_RE.search(title)
            if senior_match is not None:
                return (
                    0,
                    "senior_executive",
                    "excluded_senior_or_executive_role",
                    senior_match.group(0),
                )

    return 3, "unspecified", None, None


def _has_mandatory_hybrid_or_onsite(description: str) -> re.Match[str] | None:
    """Return match only if description has a non-negated, non-optional hybrid/on-site mandate."""
    for raw_clause in re.split(r"[\n\r.;•|!?]+", description or ""):
        cl = normalize_text(raw_clause)
        if not cl:
            continue
        m = _match_non_negated((_HYBRID_OR_ONSITE_RE,), cl)
        if m is not None and _OPTIONAL_ONSITE_CLAUSE_RE.search(cl) is None:
            return m
    return None


def _matches_allowed_city(text: str, loc_cfg: dict[str, Any]) -> bool:
    cities = [normalize_text(str(c)).lower() for c in (loc_cfg.get("onsiteHybridAllowedCities") or []) if str(c).strip()]
    postal_prefix = normalize_text(str(loc_cfg.get("onsiteHybridPostalPrefix") or ""))
    postal_range = loc_cfg.get("onsiteHybridPostalRange") or []

    low = text.lower()
    for city in cities:
        if re.search(rf"(?<!\w){re.escape(city)}(?!\w)", low):
            return True
    if postal_prefix and re.search(rf"\b{re.escape(postal_prefix)}\d{{2,}}\b", low):
        return True
    if isinstance(postal_range, (list, tuple)) and len(postal_range) == 2:
        try:
            lo, hi = int(postal_range[0]), int(postal_range[1])
            for m in re.finditer(r"\b(\d{4,6})\b", low):
                val = int(m.group(1))
                if lo <= val <= hi:
                    return True
        except (TypeError, ValueError):
            pass
    return False


def _matches_allowed_remote_country(text: str, countries: Sequence[str]) -> bool:
    low = text.lower()
    for c in countries:
        cl = normalize_text(str(c)).lower()
        if not cl:
            continue
        if len(cl) <= 3:
            if re.search(rf"(?i)(?:\bremote[\s\-/(]+{re.escape(cl)}\b|\bin\s+{re.escape(cl)}\b|\({re.escape(cl)}\))", low):
                return True
        elif cl == "deutschland":
            if re.search(r"(?<!\w)deutschland(?:s|weit)?(?!\w)", low):
                return True
        elif re.search(rf"(?<!\w){re.escape(cl)}(?!\w)", low):
            return True
    return False


def _detect_disallowed_remote_region(text: str, allowed_countries: Sequence[str]) -> str | None:
    allowed_set = {normalize_text(str(c)).lower() for c in allowed_countries if str(c).strip()}
    for m in re.finditer(r"(?i)\bremote\b[^\n.;]{0,40}\b([A-Za-zÄÖÜäöüß.\s]{2,20})\b", text):
        tail = m.group(1).strip().lower()
        for region in _COMMON_COUNTRY_MARKERS:
            if region in allowed_set:
                continue
            if re.search(rf"(?<!\w){re.escape(region)}(?!\w)", tail):
                return m.group(0)
    return None


def _check_location(
    title: str,
    location: str,
    description: str,
    remote_flag: bool | None,
    *,
    loc_cfg: dict[str, Any],
) -> tuple[str, str | None, str | None]:
    """Enforce configurable onsite/hybrid cities and remote countries (open by default)."""
    loc_norm = normalize_text(location)
    title_loc = normalize_text(f"{title} | {location}")
    combined = normalize_text(f"{title} | {location} | {description}")

    allowed_cities = [str(c).strip() for c in (loc_cfg.get("onsiteHybridAllowedCities") or []) if str(c).strip()]
    allowed_countries = [str(c).strip() for c in (loc_cfg.get("remoteAllowedCountries") or []) if str(c).strip()]
    allow_any_onsite = bool(loc_cfg.get("allowAnyOnsite", not bool(allowed_cities)))
    allow_any_remote = bool(loc_cfg.get("allowAnyRemote", not bool(allowed_countries)))

    m_remote = _match_non_negated((_REMOTE_SIGNAL_RE,), combined)
    has_remote = bool(remote_flag is True or m_remote is not None)
    has_remote_in_header = bool(remote_flag is True or _REMOTE_SIGNAL_RE.search(title_loc) is not None)
    has_full_remote_explicit = bool(
        remote_flag is True or _FULL_REMOTE_EXPLICIT_RE.search(combined) is not None
    )

    if allow_any_onsite and allow_any_remote:
        if has_remote and (has_remote_in_header or has_full_remote_explicit):
            return "remote_general", None, None
        return "onsite_general", None, None

    has_allowed_city = False
    if allowed_cities or loc_cfg.get("onsiteHybridPostalPrefix") or loc_cfg.get("onsiteHybridPostalRange"):
        has_allowed_city = _matches_allowed_city(title_loc, loc_cfg)
        if not has_allowed_city and not loc_norm:
            has_allowed_city = _matches_allowed_city(description, loc_cfg)

    if has_allowed_city:
        return "onsite_allowed", None, None

    hybrid_in_loc_or_title = _match_non_negated((_HYBRID_OR_ONSITE_RE,), title_loc) is not None
    hybrid_body_m = _has_mandatory_hybrid_or_onsite(description)
    has_allowed_country_in_header = (
        _matches_allowed_remote_country(title_loc, allowed_countries) if allowed_countries else False
    )
    is_hybrid_or_onsite = hybrid_in_loc_or_title or (
        hybrid_body_m is not None
        and not (has_full_remote_explicit and (allow_any_remote or has_allowed_country_in_header))
    )

    if is_hybrid_or_onsite and not allow_any_onsite:
        quote = loc_norm or (hybrid_body_m.group(0) if hybrid_body_m else title_loc[:80])
        return "excluded", "excluded_location_outside_allowed", quote

    if has_remote:
        if allow_any_remote:
            return "remote_allowed", None, None
        # Reject explicit non-allowed city onsite+partial-homeoffice stubs unless 100% remote
        if not allow_any_onsite and loc_norm and not has_remote_in_header and not has_full_remote_explicit:
            return "excluded", "excluded_location_outside_allowed", loc_norm
        has_country = _matches_allowed_remote_country(combined, allowed_countries)
        foreign_quote = _detect_disallowed_remote_region(title_loc, allowed_countries) or _detect_disallowed_remote_region(
            description, allowed_countries
        )
        if foreign_quote and not has_allowed_country_in_header:
            return "excluded", "excluded_remote_outside_allowed", foreign_quote
        if has_country:
            return "remote_allowed", None, None
        return "excluded", "excluded_remote_outside_allowed", loc_norm or (m_remote.group(0) if m_remote else "Remote")

    if allow_any_onsite:
        return "onsite_general", None, None

    return "excluded", "excluded_location_outside_allowed", loc_norm or title_loc[:80]


def _check_student_and_degree(
    combined: str,
    *,
    stu_cfg: dict[str, Any],
) -> tuple[str | None, str | None]:
    """Check configurable student-enrollment restrictions and excluded degree mandates."""
    if bool(stu_cfg.get("excludeFachstudiumOnly", False)):
        if not _FACHSTUDIUM_ALLOW_OVERRIDE_RE.search(combined):
            for pat in _FACHSTUDIUM_EXCLUDE_RE:
                m = pat.search(combined)
                if m is not None:
                    return "excluded_fachstudium_required", m.group(0)

    if bool(stu_cfg.get("excludeCompletedCsStemDegree", False)):
        custom_kw = [str(x).strip() for x in (stu_cfg.get("excludedDegreeKeywords") or []) if str(x).strip()]
        patterns = (
            tuple(
                re.compile(
                    rf"(?i)\b(?:abgeschlossen\w*|completed|required)\s+(?:bachelor|master|university|hochschul)?[-\s]*(?:studium|degree|abschluss)\s*(?:der|des|in|im\s+bereich)?\s*{re.escape(kw)}\b"
                )
                for kw in custom_kw
            )
            if custom_kw
            else _DEFAULT_EXCLUDED_DEGREE_RE
        )
        for pat in patterns:
            m = _match_non_negated((pat,), combined)
            if m is not None:
                return "excluded_completed_target_degree", m.group(0)

    return None, None


def _check_language_ceiling(
    raw_text: str,
    *,
    lang_cfg: dict[str, Any],
) -> tuple[str | None, str | None]:
    """Enforce configurable CEFR language ceiling while ignoring exempt/native languages."""
    if not bool(lang_cfg.get("enabled", False)):
        return None, None
    max_cefr = str(lang_cfg.get("maxCefr") or "C2").strip().upper()
    max_rank = _CEFR_LEVEL_ORDER.get(max_cefr, 6)
    if max_rank >= 6:
        return None, None

    disallowed_levels = [lvl for lvl, rank in _CEFR_LEVEL_ORDER.items() if rank > max_rank]
    level_tokens = list(disallowed_levels) + [r"muttersprach\w*", r"native(?:[- ]level|\s+speaker)?", r"mother\s+tongue"]
    level_group = "|".join(re.escape(l) if l in _CEFR_LEVEL_ORDER else l for l in level_tokens)

    checked_langs = [
        normalize_text(str(x)).lower()
        for x in (lang_cfg.get("checkedLanguages") or ["deutsch", "german", "englisch", "english"])
        if str(x).strip()
    ]
    exempt_langs = [
        normalize_text(str(x)).lower()
        for x in (lang_cfg.get("exemptLanguages") or [])
        if str(x).strip()
    ]
    lang_patterns: list[str] = []
    for lang in checked_langs:
        if lang in ("deutsch", "englisch"):
            lang_patterns.append(rf"{re.escape(lang)}(?:kenntnisse|sprach\w*|niveau)?")
        else:
            lang_patterns.append(re.escape(lang))
    lang_group = "|".join(lang_patterns)

    patterns = (
        re.compile(rf"(?i)\b(?:{lang_group})\b[^\n.;]{{0,45}}\b(?:{level_group})\b"),
        re.compile(rf"(?i)\b(?:{level_group})\b[^\n.;]{{0,45}}\b(?:{lang_group})\b"),
        re.compile(rf"(?i)\b(?:{lang_group})\b[^\n.;]{{0,45}}\bverhandlungssicher\w*\b"),
        re.compile(rf"(?i)\bverhandlungssicher\w*[^\n.;]{{0,45}}\b(?:{lang_group})\b"),
        re.compile(rf"(?i)\b(?:sprachniveau|niveau|level|mind\.?|mindestens|at\s+least)\s*[:\-]?\s*\b(?:{'|'.join(disallowed_levels)})\b"),
    )

    exempt_re = (
        re.compile(rf"(?i)\b(?:{'|'.join(re.escape(e) for e in exempt_langs)})\b[^\n.;]{{0,30}}\b(?:muttersprach\w*|native|c1|c2|c1/c2)\b")
        if exempt_langs
        else None
    )

    for clause in re.split(r"[\n\r.;|•]+", raw_text):
        cl = normalize_text(clause)
        if not cl:
            continue
        if exempt_re is not None:
            cl = exempt_re.sub("", cl)
        cl = _DRIVING_C1_RE.sub("", cl)
        for pat in patterns:
            m = _match_non_negated((pat,), cl)
            if m is not None:
                return "excluded_language_above_max_cefr", m.group(0)
    return None, None


def evaluate_hard_filters(
    job: dict[str, Any],
    *,
    settings: dict[str, Any] | None = None,
) -> PrefilterResult:
    """Run deterministic Stage 0 eligibility filters driven by settings.json."""
    filters_cfg = (settings or {}).get("filters") or {}
    emp_cfg = filters_cfg.get("employment") or {}
    loc_cfg = filters_cfg.get("location") or {}
    stu_cfg = filters_cfg.get("studentStatus") or {}
    lang_cfg = filters_cfg.get("languageCeiling") or {}

    title = normalize_text(str(job.get("title", "")))
    location = normalize_text(str(job.get("location", "")))
    description = normalize_text(str(job.get("description", "")))
    skills = normalize_text(str(job.get("skills", "")))
    raw_emp = job.get("employment_type", "")
    if isinstance(raw_emp, (list, tuple)):
        emp_str = normalize_text(" ".join(str(x) for x in raw_emp))
    else:
        emp_str = normalize_text(str(raw_emp or ""))
    remote_raw = job.get("remote")
    remote_flag = bool(remote_raw) if isinstance(remote_raw, bool) else None

    combined = normalize_text(f"{title}\n{location}\n{emp_str}\n{description}\n{skills}")

    reasons: list[str] = []
    quotes: list[str] = []

    valid_through = job.get("valid_through") or job.get("validThrough")
    if valid_through and is_valid_through_expired(str(valid_through)):
        reasons.append("excluded_expired_posting")
        quotes.append(f"validThrough={valid_through}")

    if not _has_substantive_description(title, location, description):
        reasons.append("excluded_missing_description")
        quotes.append((description or title)[:120] or "empty_description")

    prio_tier, emp_kind, emp_reason, emp_quote = _classify_employment(
        title, emp_str, description, emp_cfg=emp_cfg
    )
    if emp_reason:
        reasons.append(emp_reason)
        if emp_quote:
            quotes.append(emp_quote)

    loc_mode, loc_reason, loc_quote = _check_location(
        title, location, description, remote_flag, loc_cfg=loc_cfg
    )
    if loc_reason:
        reasons.append(loc_reason)
        if loc_quote:
            quotes.append(loc_quote)

    stu_reason, stu_quote = _check_student_and_degree(combined, stu_cfg=stu_cfg)
    if stu_reason:
        reasons.append(stu_reason)
        if stu_quote:
            quotes.append(stu_quote)

    raw_for_lang = "\n".join(
        str(part)
        for part in (
            job.get("title", ""),
            job.get("location", ""),
            emp_str,
            job.get("description", ""),
            job.get("skills", ""),
        )
        if part
    )
    lang_reason, lang_quote = _check_language_ceiling(raw_for_lang, lang_cfg=lang_cfg)
    if lang_reason:
        reasons.append(lang_reason)
        if lang_quote:
            quotes.append(lang_quote)

    passed = len(reasons) == 0
    return PrefilterResult(
        passed=passed,
        verdict="ELIGIBLE" if passed else "INELIGIBLE",
        priority_tier=prio_tier if passed else 0,
        employment_kind=emp_kind,
        location_mode=loc_mode,
        exclusion_reasons=tuple(reasons),
        disqualifier_quote=quotes[0] if quotes else None,
    )
