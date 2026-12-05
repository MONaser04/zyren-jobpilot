"""Stage 0 job ingestion, JSON-LD/Readability parsing, liveness checks, and Stage 0 filtering CLI."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final
from urllib.parse import parse_qsl, urlencode, urljoin, urlsplit, urlunsplit

from lxml import etree as lxml_etree
from lxml import html as lxml_html

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from common.filters import (
    FILTER_VERSION,
    evaluate_hard_filters,
    has_heading_closure_phrase,
    is_valid_through_expired,
)
from common.ledger import (
    DEFAULT_BACKUP_PATH,
    DEFAULT_DB_PATH,
    DEFAULT_FRESHNESS_DAYS,
    DEFAULT_TIMEZONE,
    backup_ledger,
    connect,
    consume_daily_source_quota,
    get_board_last_ingested_map,
    get_source_state,
    init_ledger,
    init_schema,
    is_board_within_cooldown,
    mark_board_ingested,
    normalize_posted_at,
    rolling_cutoff_day,
    save_source_discovery_cache,
)
from common.ratelimit import AtsLimiter, BlockedHostError, ResponseTooLargeError
from common.textnorm import normalize_text, normalized_hash

DEFAULT_SETTINGS_PATH: Final[Path] = Path("/workspace/config/settings.json")
# Structured ATS API/XML feeds can exceed 2 MB; keep 2 MB default for arbitrary HTML/liveness fetches
# and allow 16 MB for structured ATS JSON/XML feeds and RSS indexes.
_ATS_API_FEED_MAX_BYTES: Final[int] = 16 * 1024 * 1024
_ATS_API_BOARD_TYPES: Final[frozenset[str]] = frozenset(
    {
        "greenhouse",
        "lever",
        "ashby",
        "smartrecruiters",
        "personio",
        "workable",
        "recruitee",
        "workingstudentjobs",
        "germantechjobs",
        "4dayweek",
        "backinjob",
        "arbeitnow",
        "himalayas",
        "jobicy",
        "remoteok",
        "weworkremotely",
        "workingnomads",
        "remotive",
        "bund",
        "rss",
    }
)
_XML_SAFE_PARSER: Final[lxml_etree.XMLParser] = lxml_etree.XMLParser(
    resolve_entities=False,
    no_network=True,
    huge_tree=True,
    recover=True,
)
_RESERVED_ATS_SLUGS: Final[frozenset[str]] = frozenset(
    {
        "www",
        "api",
        "app",
        "static",
        "assets",
        "cdn",
        "help",
        "support",
        "blog",
        "docs",
        "status",
        "embed",
        "j",
        "o",
        "en",
        "de",
        "recruitee",
        "workable",
        "personio",
        "greenhouse",
        "lever",
        "ashbyhq",
    }
)
_SLUG_RE: Final[re.Pattern[str]] = re.compile(r"^[a-z0-9][a-z0-9-]{1,62}$")
_DIRECT_ATS_ORIGINS: Final[frozenset[str]] = frozenset(
    {"greenhouse", "lever", "ashby", "smartrecruiters", "personio", "workable", "recruitee", "jsonld"}
)
_TRACKING_QUERY_PARAMS: Final[frozenset[str]] = frozenset(
    {
        "utm_source",
        "utm_medium",
        "utm_campaign",
        "utm_term",
        "utm_content",
        "gh_src",
        "lever-source",
        "source",
        "ref",
        "fbclid",
        "gclid",
        "mc_cid",
        "mc_eid",
    }
)
_PRELIMINARY_LOC_HINTS: Final[tuple[str, ...]] = (
    "remote",
    "homeoffice",
    "home office",
    "home-office",
    "hybrid",
    "onsite",
    "on-site",
)


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def load_settings(settings_path: Path = DEFAULT_SETTINGS_PATH) -> dict[str, Any]:
    """Load pipeline configuration from settings.json."""
    return json.loads(settings_path.read_text(encoding="utf-8"))


def canonical_apply_url_key(url: str) -> str:
    """Canonicalize an application URL for deterministic deduplication."""
    raw = normalize_text(url)
    if not raw:
        return ""
    parts = urlsplit(raw)
    scheme = parts.scheme.lower() or "https"
    netloc = parts.netloc.lower().rstrip(".")
    path = parts.path.rstrip("/") or "/"
    kept_query = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=False)
        if k.lower() not in _TRACKING_QUERY_PARAMS
    ]
    kept_query.sort()
    query = urlencode(kept_query)
    return urlunsplit((scheme, netloc, path, query, ""))


def canonical_title_key(company: str, title: str) -> str:
    """Compute case- and whitespace-normalized SHA-256 key for (company, title) dedup."""
    norm_company = normalize_text(company).casefold()
    norm_title = normalize_text(title).casefold()
    if not norm_company and not norm_title:
        return ""
    return normalized_hash(f"{norm_company}|{norm_title}")


INCOMPLETE_DESCRIPTION_THRESHOLD: Final[int] = 120


class KnownJobIndex:
    """In-memory index of already-known jobs/listings to skip redundant detail HTTP requests."""

    def __init__(self, conn: Any | None = None) -> None:
        self.url_keys: set[str] = set()
        self.title_keys: set[str] = set()
        self.listings: set[tuple[str, str]] = set()
        self.incomplete_url_keys: set[str] = set()
        self.incomplete_title_keys: set[str] = set()
        self.incomplete_listings: set[tuple[str, str]] = set()
        if conn is not None:
            incomplete_job_ids: set[int] = set()
            for row in conn.execute(
                """
                SELECT id, apply_url_key, title_key, company, title, closed_at,
                       LENGTH(TRIM(COALESCE(description, ''))) AS desc_len
                FROM jobs
                """
            ).fetchall():
                jid = int(row["id"])
                is_incomplete = row["closed_at"] is None and int(row["desc_len"] or 0) < INCOMPLETE_DESCRIPTION_THRESHOLD
                if is_incomplete:
                    incomplete_job_ids.add(jid)
                uk = str(row["apply_url_key"] or "")
                tk = str(row["title_key"] or "")
                comp_tk = canonical_title_key(str(row["company"] or ""), str(row["title"] or ""))
                if uk:
                    self.url_keys.add(uk)
                    if is_incomplete:
                        self.incomplete_url_keys.add(uk)
                if tk:
                    self.title_keys.add(tk)
                    if is_incomplete:
                        self.incomplete_title_keys.add(tk)
                if comp_tk:
                    self.title_keys.add(comp_tk)
                    if is_incomplete:
                        self.incomplete_title_keys.add(comp_tk)
            for row in conn.execute("SELECT job_id, source_id, external_id FROM job_listings").fetchall():
                sid = str(row["source_id"] or "")
                eid = str(row["external_id"] or "")
                if sid and eid:
                    pair = (sid, eid)
                    self.listings.add(pair)
                    if int(row["job_id"] or 0) in incomplete_job_ids:
                        self.incomplete_listings.add(pair)

    def is_known(
        self,
        *,
        source_id: str = "",
        external_id: str = "",
        apply_url: str = "",
        listing_url: str = "",
        company: str = "",
        title: str = "",
        skip_if_incomplete: bool = True,
    ) -> bool:
        """Return True if known with substantive description (allowing backfill for short stubs)."""
        if source_id and external_id and (source_id, external_id) in self.listings:
            if not (skip_if_incomplete and (source_id, external_id) in self.incomplete_listings):
                return True
        for candidate_url in (apply_url, listing_url):
            if candidate_url:
                uk = canonical_apply_url_key(candidate_url)
                if uk and uk in self.url_keys:
                    if not (skip_if_incomplete and uk in self.incomplete_url_keys):
                        return True
        if company and title:
            tk = canonical_title_key(company, title)
            if tk and tk in self.title_keys:
                if not (skip_if_incomplete and tk in self.incomplete_title_keys):
                    return True
        return False

    def remember(self, record: dict[str, Any]) -> None:
        """Record newly extracted job keys in-cycle so subsequent adapters skip duplicates."""
        sid = str(record.get("source_id") or "")
        eid = str(record.get("external_id") or "")
        desc_len = len(normalize_text(str(record.get("description") or "")))
        is_complete = desc_len >= INCOMPLETE_DESCRIPTION_THRESHOLD
        if sid and eid:
            pair = (sid, eid)
            self.listings.add(pair)
            if is_complete:
                self.incomplete_listings.discard(pair)
        for candidate_url in (
            str(record.get("apply_url") or ""),
            str(record.get("listing_url") or ""),
        ):
            if candidate_url:
                uk = canonical_apply_url_key(candidate_url)
                if uk:
                    self.url_keys.add(uk)
                    if is_complete:
                        self.incomplete_url_keys.discard(uk)
        comp = str(record.get("company") or "")
        title = str(record.get("title") or "")
        if comp and title:
            tk = canonical_title_key(comp, title)
            if tk:
                self.title_keys.add(tk)
                if is_complete:
                    self.incomplete_title_keys.discard(tk)


@dataclass
class IngestContext:
    """Shared ingestion runtime context (DB connection, dedup index, rolling freshness cutoff)."""

    conn: Any | None = None
    known_index: KnownJobIndex = field(default_factory=KnownJobIndex)
    cutoff_day: str | None = None
    tz_name: str = DEFAULT_TIMEZONE
    max_age_days: int = DEFAULT_FRESHNESS_DAYS
    settings: dict[str, Any] | None = None


def _resolve_url(base_url: str, href: str) -> str:
    """Resolve possibly relative href against base_url cleanly."""
    clean = normalize_text(href)
    if not clean:
        return ""
    return urljoin(base_url, clean)


def _url_host_blocked(url: str, limiter: AtsLimiter) -> bool:
    """Return True if URL hostname is blocked or path violates per-host robots rule."""
    clean = normalize_text(url)
    if not clean:
        return False
    parts = urlsplit(clean)
    if not parts.hostname:
        return False
    host = parts.hostname.lower().rstrip(".")
    return limiter.is_blocked_host(host) or limiter.is_blocked_path(host, parts.path or "/")


def _is_stale_raw_date(raw_posted_at: Any, context: IngestContext | None) -> bool:
    """Return True when raw_posted_at parses to a calendar day older than cutoff_day."""
    if context is None or not context.cutoff_day or raw_posted_at is None:
        return False
    _norm, day = normalize_posted_at(raw_posted_at, tz_name=context.tz_name)
    return bool(day and day < context.cutoff_day)


def _should_skip_before_detail(
    *,
    limiter: AtsLimiter,
    context: IngestContext | None,
    source_id: str,
    external_id: str,
    apply_url: str = "",
    listing_url: str = "",
    company: str = "",
    title: str = "",
    loc_text: str = "",
    posted_at: Any = None,
    require_preliminary: bool = True,
) -> str | None:
    """Return skip reason before making a second-hop detail HTTP GET, else None."""
    if _url_host_blocked(apply_url, limiter) or _url_host_blocked(listing_url, limiter):
        return "blocked_url"
    if _is_stale_raw_date(posted_at, context):
        return "stale_posted_day"
    if context is not None and context.known_index.is_known(
        source_id=source_id,
        external_id=external_id,
        apply_url=apply_url,
        listing_url=listing_url,
        company=company,
        title=title,
    ):
        return "already_known"
    if require_preliminary and not _preliminary_location_candidate(
        loc_text, title, context.settings if context else None
    ):
        return "prelim_filtered"
    return None


def _join_non_empty(val: Any) -> str:
    """Flatten string/list/dict fields into a normalized comma-separated string."""
    if val is None:
        return ""
    if isinstance(val, str):
        return normalize_text(val)
    if isinstance(val, dict):
        for k in ("name", "label", "title", "value"):
            if val.get(k):
                return normalize_text(str(val[k]))
        return ""
    if isinstance(val, list):
        parts = [_join_non_empty(item) for item in val]
        seen: set[str] = set()
        unique: list[str] = []
        for p in parts:
            key = p.lower()
            if p and key not in seen:
                seen.add(key)
                unique.append(p)
        return ", ".join(unique)
    return normalize_text(str(val))


def _parse_rss_feed(xml_text: str) -> list[dict[str, str]]:
    """Parse RSS 2.0 or Atom feed XML safely into normalized item dictionaries."""
    if not xml_text or not xml_text.strip():
        return []
    try:
        root = lxml_etree.fromstring(xml_text.encode("utf-8"), parser=_XML_SAFE_PARSER)
    except Exception:
        return []
    if root is None:
        return []

    def _local(tag: Any) -> str:
        return str(tag).split("}")[-1].lower() if tag else ""

    items: list[dict[str, str]] = []
    for elem in root.iter():
        lname = _local(elem.tag)
        if lname not in ("item", "entry"):
            continue
        entry: dict[str, str] = {}
        categories: list[str] = []
        for child in elem:
            cname = _local(child.tag)
            if not cname:
                continue
            if cname == "link":
                href = normalize_text(str(child.attrib.get("href") or ""))
                val = href or normalize_text("".join(child.itertext()))
                if val:
                    entry["link"] = val
            elif cname == "category":
                cval = normalize_text(str(child.attrib.get("term") or "".join(child.itertext())))
                if cval:
                    categories.append(cval)
            else:
                val = normalize_text("".join(child.itertext()))
                if val and cname not in entry:
                    entry[cname] = val
        if categories:
            entry["category"] = ", ".join(categories)
        if entry.get("title") or entry.get("link"):
            items.append(entry)
    return items


def _unescape_html_entities(text: str) -> str:
    """Decode HTML character entities (up to 2 passes for double-escaped ATS payloads)."""
    decoded = text
    for _ in range(2):
        if "&" not in decoded:
            break
        unescaped = html.unescape(decoded)
        if unescaped == decoded:
            break
        decoded = unescaped
    return decoded


def html_to_text(raw_html: str) -> str:
    """Extract normalized readable text from HTML markup using lxml."""
    if not raw_html or not raw_html.strip():
        return ""
    decoded_html = _unescape_html_entities(raw_html)
    if "<" not in decoded_html or ">" not in decoded_html:
        return normalize_text(decoded_html)
    try:
        doc = lxml_html.fromstring(decoded_html)
    except Exception:
        return normalize_text(decoded_html)

    for bad_tag in doc.xpath("//script | //style | //noscript | //svg | //template"):
        parent = bad_tag.getparent()
        if parent is not None:
            parent.remove(bad_tag)

    extracted = normalize_text(" ".join(doc.itertext()))
    return normalize_text(_unescape_html_entities(extracted))


def readability_extract(raw_html: str) -> tuple[str, str]:
    """Extract (primary_heading, main_body_text) from HTML via Readability-style selection."""
    if not raw_html or not raw_html.strip():
        return "", ""
    decoded_html = _unescape_html_entities(raw_html)
    try:
        doc = lxml_html.fromstring(decoded_html)
    except Exception:
        return "", normalize_text(decoded_html)

    heading = ""
    for xp in ("//h1", "//h2", "//title"):
        nodes = doc.xpath(xp)
        if nodes:
            candidate = normalize_text(" ".join(nodes[0].itertext()))
            if candidate:
                heading = candidate
                break

    for bad in doc.xpath("//script | //style | //noscript | //nav | //footer | //aside | //svg"):
        parent = bad.getparent()
        if parent is not None:
            parent.remove(bad)

    main_nodes = doc.xpath("//main | //article | //*[@role='main']")
    target = main_nodes[0] if main_nodes else (doc.body if doc.find("body") is not None else doc)
    text = normalize_text(" ".join(target.itertext()))
    return heading, text


def _iter_jsonld_objects(node: Any) -> list[dict[str, Any]]:
    """Flatten JSON-LD dict/list/@graph nodes into object dicts."""
    found: list[dict[str, Any]] = []
    if isinstance(node, list):
        for item in node:
            found.extend(_iter_jsonld_objects(item))
    elif isinstance(node, dict):
        found.append(node)
        if "@graph" in node:
            found.extend(_iter_jsonld_objects(node["@graph"]))
    return found


def _is_job_posting_type(raw_type: Any) -> bool:
    if isinstance(raw_type, str):
        return raw_type.split("/")[-1].lower() == "jobposting"
    if isinstance(raw_type, list):
        return any(str(t).split("/")[-1].lower() == "jobposting" for t in raw_type)
    return False


def _format_jsonld_location(obj: dict[str, Any]) -> tuple[str, bool]:
    """Extract human location string and TELECOMMUTE remote flag from a JobPosting JSON-LD object."""
    is_remote = str(obj.get("jobLocationType", "")).upper() == "TELECOMMUTE"
    loc_parts: list[str] = []

    raw_loc = obj.get("jobLocation")
    locs = raw_loc if isinstance(raw_loc, list) else ([raw_loc] if raw_loc else [])
    for loc in locs:
        if isinstance(loc, str):
            loc_parts.append(loc)
            continue
        if not isinstance(loc, dict):
            continue
        addr = loc.get("address")
        if isinstance(addr, str):
            loc_parts.append(addr)
        elif isinstance(addr, dict):
            locality = normalize_text(str(addr.get("addressLocality", "")))
            postal = normalize_text(str(addr.get("postalCode", "")))
            country = addr.get("addressCountry")
            country_str = (
                normalize_text(str(country.get("name", "")))
                if isinstance(country, dict)
                else normalize_text(str(country or ""))
            )
            loc_parts.extend(p for p in (postal, locality, country_str) if p)

    app_req = obj.get("applicantLocationRequirements")
    reqs = app_req if isinstance(app_req, list) else ([app_req] if app_req else [])
    for req in reqs:
        if isinstance(req, str):
            loc_parts.append(req)
        elif isinstance(req, dict) and req.get("name"):
            loc_parts.append(normalize_text(str(req["name"])))

    if is_remote and not any("remote" in p.lower() for p in loc_parts):
        loc_parts.insert(0, "Remote")

    # Preserve order while deduplicating location tokens
    seen: set[str] = set()
    unique_parts: list[str] = []
    for p in loc_parts:
        key = p.lower()
        if p and key not in seen:
            seen.add(key)
            unique_parts.append(p)
    return ", ".join(unique_parts), is_remote


def extract_jsonld_job_postings(
    raw_html: str,
    *,
    page_url: str,
    default_company: str = "",
    default_location: str = "",
) -> list[dict[str, Any]]:
    """Parse schema.org/JobPosting script blocks from HTML before falling back to Readability."""
    if not raw_html or not raw_html.strip():
        return []
    try:
        doc = lxml_html.fromstring(raw_html)
    except Exception:
        return []

    postings: list[dict[str, Any]] = []
    for script in doc.xpath("//script[@type='application/ld+json']"):
        payload_text = (script.text or "").strip()
        if not payload_text:
            continue
        try:
            parsed = json.loads(payload_text)
        except json.JSONDecodeError:
            continue
        for obj in _iter_jsonld_objects(parsed):
            if not _is_job_posting_type(obj.get("@type")):
                continue
            title = normalize_text(str(obj.get("title") or obj.get("name") or ""))
            if not title:
                continue
            org = obj.get("hiringOrganization")
            company = (
                normalize_text(str(org.get("name", "")))
                if isinstance(org, dict)
                else normalize_text(str(org or ""))
            ) or default_company
            loc_str, is_remote = _format_jsonld_location(obj)
            if not loc_str and default_location:
                loc_str = default_location
            emp_type = obj.get("employmentType", "")
            if isinstance(emp_type, list):
                emp_type = " ".join(str(x) for x in emp_type)
            desc = html_to_text(str(obj.get("description", "")))
            valid_through = normalize_text(str(obj.get("validThrough", ""))) or None
            date_posted = normalize_text(str(obj.get("datePosted", ""))) or None
            apply_url = normalize_text(str(obj.get("url") or page_url))
            ext_id = normalize_text(
                str(
                    (obj.get("identifier") or {}).get("value")
                    if isinstance(obj.get("identifier"), dict)
                    else (obj.get("identifier") or apply_url)
                )
            )
            postings.append(
                {
                    "external_id": ext_id,
                    "title": title,
                    "company": company,
                    "location": loc_str,
                    "remote": is_remote if is_remote else None,
                    "employment_type": str(emp_type),
                    "description": desc,
                    "skills": normalize_text(str(obj.get("skills", ""))),
                    "posted_at": date_posted,
                    "valid_through": valid_through,
                    "apply_url": apply_url,
                    "listing_url": page_url,
                    "origin": "jsonld",
                    "expired_via_valid_through": is_valid_through_expired(valid_through),
                }
            )
    return postings


def check_url_liveness(
    url: str,
    limiter: AtsLimiter,
    *,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Perform HTTP GET liveness verification (404/410, heading closure phrase, validThrough)."""
    checked_at = utc_now_iso()
    try:
        resp = limiter.get(url)
    except BlockedHostError as exc:
        return {
            "url": url,
            "status_code": None,
            "is_open": False,
            "closed_reason": f"blocked_host: {exc}",
            "valid_through": None,
            "checked_at": checked_at,
        }

    if resp.status_code in (404, 410):
        return {
            "url": resp.url,
            "status_code": resp.status_code,
            "is_open": False,
            "closed_reason": f"http_{resp.status_code}",
            "valid_through": None,
            "checked_at": checked_at,
        }

    heading, _ = readability_extract(resp.text)
    closure_phrase = has_heading_closure_phrase(heading)
    if closure_phrase:
        return {
            "url": resp.url,
            "status_code": resp.status_code,
            "is_open": False,
            "closed_reason": f"heading_closure:{closure_phrase}",
            "valid_through": None,
            "checked_at": checked_at,
        }

    jsonld_posts = extract_jsonld_job_postings(resp.text, page_url=resp.url)
    valid_through = None
    for jp in jsonld_posts:
        vt = jp.get("valid_through")
        if vt:
            valid_through = vt
            if is_valid_through_expired(vt, now=now):
                return {
                    "url": resp.url,
                    "status_code": resp.status_code,
                    "is_open": False,
                    "closed_reason": f"valid_through_expired:{vt}",
                    "valid_through": vt,
                    "checked_at": checked_at,
                }

    return {
        "url": resp.url,
        "status_code": resp.status_code,
        "is_open": 200 <= resp.status_code < 400,
        "closed_reason": None if 200 <= resp.status_code < 400 else f"http_{resp.status_code}",
        "valid_through": valid_through,
        "checked_at": checked_at,
    }


_PRELIM_STUDENT_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)(?:\bwerkstudent(?:in|en)?\b|\bworking\s+student\b|\bstudent(?:en|ische[rns]?)?\b|"
    r"\bhiwi\b|\bminijob\b|\bmini[\s-]*job\b|\bpart[\s-]*time\b|\bteilzeit\b|"
    r"\bintern(?:ship)?\b|\bpraktik(?:ant(?:in|en)?|um)\b|\baushilfe\b|\btrainee\b)"
)
_PRELIM_SENIORITY_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)(?:\bsenior\b|\bsr\.?(?=\s|$|,|/|\))|\bstaff\b|\bprincipal\b|\bdirector\b|"
    r"\bvp\b|\bvice\s+president\b|\bhead\s+of\b|\bchief\b|"
    r"\b(?:ceo|cto|cfo|coo|cpo|cmo|cio|ciso|cro)\b|"
    r"\baccount\s+executive\b|\bsolutions?\s+architect\b|\benterprise\s+architect\b|\barchitect\b|"
    r"\bmanager\b|\bteam\s*lead(?:er)?\b|\btech(?:nical)?\s+lead\b|\bgeschäftsführer(?:in)?\b)"
)


def _preliminary_location_candidate(
    loc_text: str, title: str, settings: dict[str, Any] | None = None
) -> bool:
    """Cheap listing-level check before fetching optional per-job detail endpoints."""
    loc_cfg = ((settings or {}).get("filters") or {}).get("location") or {}
    allowed_cities = [str(c).strip().lower() for c in (loc_cfg.get("onsiteHybridAllowedCities") or []) if str(c).strip()]
    allowed_countries = [str(c).strip().lower() for c in (loc_cfg.get("remoteAllowedCountries") or []) if str(c).strip()]
    allow_any_onsite = bool(loc_cfg.get("allowAnyOnsite", not bool(allowed_cities)))
    allow_any_remote = bool(loc_cfg.get("allowAnyRemote", not bool(allowed_countries)))
    emp_cfg = ((settings or {}).get("filters") or {}).get("employment") or {}
    exclude_ft = bool(emp_cfg.get("excludeFulltimeUnlessStudentOrPartTime", False))

    if exclude_ft and not _PRELIM_STUDENT_RE.search(title) and _PRELIM_SENIORITY_RE.search(title):
        return False

    if allow_any_onsite and allow_any_remote:
        return True

    blob = f"{loc_text} {title}".lower()
    hints = (*_PRELIMINARY_LOC_HINTS, *allowed_cities, *allowed_countries)
    if not any(hint in blob for hint in hints):
        return False
    return True


def _board_max_bytes(board: dict[str, Any]) -> int | None:
    """Return byte cap override for structured ATS API feeds, preserving default for HTML."""
    explicit = board.get("maxBytes")
    if explicit is not None:
        return int(explicit)
    if str(board.get("type", "")).lower() in _ATS_API_BOARD_TYPES:
        return _ATS_API_FEED_MAX_BYTES
    return None


def _strip_query_param(url: str, param_name: str) -> str:
    """Return URL without the named query parameter."""
    parts = urlsplit(url)
    kept = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k != param_name]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(kept), parts.fragment))


def _set_query_params(url: str, updates: dict[str, str]) -> str:
    """Return URL with specified query parameters added or replaced."""
    parts = urlsplit(url)
    kept = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k not in updates]
    for k, v in updates.items():
        kept.append((k, v))
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(kept), parts.fragment))


def _fetch_greenhouse_board(
    board: dict[str, Any],
    limiter: AtsLimiter,
    max_details: int,
    context: IngestContext | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    feed_max_bytes = _board_max_bytes(board)
    board_url = str(board["url"])
    detail_base = str(board.get("detailBaseUrl") or "")
    eff_max_details = int(board.get("maxDetails", max_details))
    try:
        resp = limiter.get(board_url, max_bytes=feed_max_bytes)
    except ResponseTooLargeError:
        stripped = _strip_query_param(board_url, "content")
        if stripped == board_url:
            raise
        resp = limiter.get(stripped, max_bytes=feed_max_bytes)
        if not detail_base:
            parts = urlsplit(stripped)
            detail_base = f"{parts.scheme}://{parts.netloc}{parts.path.rstrip('/')}/"
    payload = json.loads(resp.text)
    raw_jobs = payload.get("jobs", []) if isinstance(payload, dict) else []
    details_fetched = 0
    details_skipped_known = 0
    company = str(board.get("company") or board["id"])
    results: list[dict[str, Any]] = []

    for item in raw_jobs:
        title = normalize_text(str(item.get("title", "")))
        loc_obj = item.get("location") or {}
        location = normalize_text(
            str(loc_obj.get("name", "") if isinstance(loc_obj, dict) else loc_obj)
        )
        apply_url = str(item.get("absolute_url") or "")
        ext_id = str(item.get("id", apply_url))
        posted_at = item.get("updated_at")
        if _url_host_blocked(apply_url, limiter) or _is_stale_raw_date(posted_at, context):
            continue
        content = str(item.get("content") or "")
        if not content and detail_base and details_fetched < eff_max_details:
            skip_reason = _should_skip_before_detail(
                limiter=limiter,
                context=context,
                source_id=str(board["id"]),
                external_id=ext_id,
                apply_url=apply_url,
                listing_url=str(board["url"]),
                company=company,
                title=title,
                loc_text=location,
                posted_at=posted_at,
                require_preliminary=True,
            )
            if skip_reason == "already_known":
                details_skipped_known += 1
            elif skip_reason is None:
                detail_resp = limiter.get(f"{detail_base}{item['id']}")
                details_fetched += 1
                if detail_resp.status_code == 200:
                    detail_data = json.loads(detail_resp.text)
                    content = str(detail_data.get("content") or "")
        desc = html_to_text(content)
        if not apply_url or not title:
            continue
        rec = {
            "source_id": board["id"],
            "external_id": ext_id,
            "title": title,
            "company": company,
            "location": location,
            "remote": "remote" in location.lower(),
            "employment_type": "",
            "description": desc,
            "skills": "",
            "posted_at": posted_at,
            "valid_through": None,
            "apply_url": apply_url,
            "listing_url": board["url"],
            "origin": "greenhouse",
            "liveness_status": resp.status_code,
        }
        if context is not None:
            context.known_index.remember(rec)
        results.append(rec)
    meta = {
        "status_code": resp.status_code,
        "bytes": len(resp.content),
        "raw_count": len(raw_jobs),
        "details_fetched": details_fetched,
        "details_skipped_known": details_skipped_known,
    }
    return results, meta


def _fetch_lever_board(
    board: dict[str, Any],
    limiter: AtsLimiter,
    _max_details: int,
    context: IngestContext | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    resp = limiter.get(board["url"], max_bytes=_board_max_bytes(board))
    raw_jobs = json.loads(resp.text)
    if not isinstance(raw_jobs, list):
        raw_jobs = []
    company = str(board.get("company") or board["id"])
    results: list[dict[str, Any]] = []

    for item in raw_jobs:
        title = normalize_text(str(item.get("text", "")))
        cats = item.get("categories") or {}
        location = normalize_text(str(cats.get("location") or ""))
        commitment = normalize_text(str(cats.get("commitment") or ""))
        workplace = normalize_text(str(item.get("workplaceType") or ""))
        parts = [str(item.get("descriptionPlain") or "")]
        for lst in item.get("lists") or []:
            parts.append(str(lst.get("text") or ""))
            parts.append(html_to_text(str(lst.get("content") or "")))
        parts.append(str(item.get("additionalPlain") or ""))
        desc = normalize_text(" ".join(p for p in parts if p))
        apply_url = str(item.get("applyUrl") or item.get("hostedUrl") or "")
        if not apply_url or not title or _url_host_blocked(apply_url, limiter):
            continue
        created_ms = item.get("createdAt")
        posted_at = (
            datetime.fromtimestamp(created_ms / 1000.0, tz=timezone.utc).isoformat()
            if isinstance(created_ms, (int, float))
            else None
        )
        if _is_stale_raw_date(posted_at, context):
            continue
        rec = {
            "source_id": board["id"],
            "external_id": str(item.get("id", apply_url)),
            "title": title,
            "company": company,
            "location": f"{location} ({workplace})".strip() if workplace else location,
            "remote": workplace.lower() == "remote" or "remote" in location.lower(),
            "employment_type": commitment,
            "description": desc,
            "skills": normalize_text(str(cats.get("team") or "")),
            "posted_at": posted_at,
            "valid_through": None,
            "apply_url": apply_url,
            "listing_url": item.get("hostedUrl") or board["url"],
            "origin": "lever",
            "liveness_status": resp.status_code,
        }
        if context is not None:
            context.known_index.remember(rec)
        results.append(rec)
    meta = {"status_code": resp.status_code, "bytes": len(resp.content), "raw_count": len(raw_jobs)}
    return results, meta


def _fetch_ashby_board(
    board: dict[str, Any],
    limiter: AtsLimiter,
    _max_details: int,
    context: IngestContext | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    resp = limiter.get(board["url"], max_bytes=_board_max_bytes(board))
    payload = json.loads(resp.text)
    raw_jobs = payload.get("jobs", []) if isinstance(payload, dict) else []
    company = str(board.get("company") or board["id"])
    results: list[dict[str, Any]] = []

    for item in raw_jobs:
        title = normalize_text(str(item.get("title", "")))
        loc_parts = [str(item.get("location") or "")]
        for sec in item.get("secondaryLocations") or []:
            if isinstance(sec, dict) and sec.get("location"):
                loc_parts.append(str(sec["location"]))
            elif isinstance(sec, str):
                loc_parts.append(sec)
        location = normalize_text(", ".join(p for p in loc_parts if p))
        is_remote = bool(item.get("isRemote")) or "remote" in location.lower()
        if is_remote and "remote" not in location.lower():
            location = f"Remote - {location}".strip(" -")
        desc = normalize_text(
            str(item.get("descriptionPlain") or html_to_text(str(item.get("descriptionHtml") or "")))
        )
        apply_url = str(item.get("applyUrl") or item.get("jobUrl") or "")
        posted_at = item.get("publishedAt")
        if not apply_url or not title or _url_host_blocked(apply_url, limiter) or _is_stale_raw_date(posted_at, context):
            continue
        rec = {
            "source_id": board["id"],
            "external_id": str(item.get("id", apply_url)),
            "title": title,
            "company": company,
            "location": location,
            "remote": is_remote,
            "employment_type": str(item.get("employmentType") or ""),
            "description": desc,
            "skills": normalize_text(str(item.get("department") or "")),
            "posted_at": posted_at,
            "valid_through": None,
            "apply_url": apply_url,
            "listing_url": item.get("jobUrl") or board["url"],
            "origin": "ashby",
            "liveness_status": resp.status_code,
        }
        if context is not None:
            context.known_index.remember(rec)
        results.append(rec)
    meta = {"status_code": resp.status_code, "bytes": len(resp.content), "raw_count": len(raw_jobs)}
    return results, meta


def _fetch_smartrecruiters_board(
    board: dict[str, Any],
    limiter: AtsLimiter,
    max_details: int,
    context: IngestContext | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    base_url = str(board["url"])
    detail_base = str(board.get("detailBaseUrl") or "")
    eff_max_details = int(board.get("maxDetails", max_details))
    page_limit = int(board.get("pageLimit", 100))
    max_pages = int(board.get("maxPages", 50))
    company = str(board.get("company") or board["id"])

    raw_jobs: list[dict[str, Any]] = []
    total_bytes = 0
    last_status = 200
    offset = 0
    pages = 0

    while pages < max_pages:
        page_url = _set_query_params(base_url, {"limit": str(page_limit), "offset": str(offset)})
        resp = limiter.get(page_url, max_bytes=_board_max_bytes(board))
        last_status = resp.status_code
        total_bytes += len(resp.content)
        payload = json.loads(resp.text)
        if not isinstance(payload, dict):
            break
        batch = payload.get("content", [])
        if not isinstance(batch, list) or not batch:
            break
        raw_jobs.extend(batch)
        pages += 1
        total_found = int(payload.get("totalFound") or len(raw_jobs))
        offset += len(batch)
        if offset >= total_found:
            break

    details_fetched = 0
    details_skipped_known = 0
    results: list[dict[str, Any]] = []

    for item in raw_jobs:
        title = normalize_text(str(item.get("name", "")))
        loc = item.get("location") or {}
        city = normalize_text(str(loc.get("city") or ""))
        country = normalize_text(str(loc.get("country") or ""))
        remote_flag = bool(loc.get("remote"))
        location = ", ".join(p for p in (city, country.upper() if country else "") if p)
        if remote_flag and "remote" not in location.lower():
            location = f"Remote, {location}".strip(", ")

        emp_type = str((item.get("typeOfEmployment") or {}).get("label") or "")
        ext_id = str(item.get("id") or "")
        apply_url = str(item.get("ref") or "")
        posted_at = item.get("releasedDate")
        if _url_host_blocked(apply_url, limiter) or _is_stale_raw_date(posted_at, context):
            continue
        desc_parts: list[str] = []

        is_candidate_title = bool(
            _PRELIM_STUDENT_RE.search(title)
            or "part" in emp_type.lower()
            or "teilzeit" in emp_type.lower()
            or not _PRELIM_SENIORITY_RE.search(title)
        )
        title_l = title.lower()
        city_l = city.lower()
        emp_l = emp_type.lower()
        loc_cfg = ((context.settings if context else None) or {}).get("filters", {}).get("location", {})
        allowed_cities = [str(c).strip().lower() for c in (loc_cfg.get("onsiteHybridAllowedCities") or []) if str(c).strip()]
        allow_any_onsite = bool(loc_cfg.get("allowAnyOnsite", not bool(allowed_cities)))
        city_match = allow_any_onsite or any(c in city_l for c in allowed_cities)
        wants_detail = bool(
            detail_base
            and details_fetched < eff_max_details
            and is_candidate_title
            and (
                city_match
                or remote_flag
                or "werkstudent" in title_l
                or "working student" in title_l
                or "minijob" in title_l
                or "hiwi" in title_l
                or "hilfskraft" in title_l
                or "student" in title_l
                or "teilzeit" in title_l
                or "part-time" in title_l
                or "part_time" in emp_l
                or "praktik" in title_l
                or "intern" in title_l
                or "aushilfe" in title_l
            )
        )
        detail_status = last_status
        is_detail_closed = False
        if wants_detail:
            skip_reason = _should_skip_before_detail(
                limiter=limiter,
                context=context,
                source_id=str(board["id"]),
                external_id=ext_id,
                apply_url=apply_url,
                listing_url=str(board["url"]),
                company=company,
                title=title,
                loc_text=location,
                posted_at=posted_at,
                require_preliminary=False,
            )
            if skip_reason == "already_known":
                details_skipped_known += 1
            elif skip_reason is None:
                detail_resp = limiter.get(f"{detail_base}{item['id']}")
                details_fetched += 1
                detail_status = detail_resp.status_code
                if detail_resp.status_code in (404, 410):
                    is_detail_closed = True
                elif detail_resp.status_code == 200:
                    detail = json.loads(detail_resp.text)
                    apply_url = str(detail.get("applyUrl") or detail.get("postingUrl") or apply_url)
                    if _url_host_blocked(apply_url, limiter):
                        continue
                    sections = (detail.get("jobAd") or {}).get("sections") or {}
                    for sec_val in sections.values():
                        if isinstance(sec_val, dict) and sec_val.get("text"):
                            desc_parts.append(html_to_text(str(sec_val["text"])))

        # Never emit or cache empty-description SmartRecruiters stubs when details were not fetched.
        if detail_base and not desc_parts and not is_detail_closed:
            continue

        if not apply_url or not title:
            continue
        rec = {
            "source_id": board["id"],
            "external_id": ext_id or apply_url,
            "title": title,
            "company": company,
            "location": location,
            "remote": remote_flag,
            "employment_type": emp_type,
            "description": normalize_text(" ".join(desc_parts)),
            "skills": "",
            "posted_at": posted_at,
            "valid_through": None,
            "apply_url": apply_url,
            "listing_url": board["url"],
            "origin": "smartrecruiters",
            "liveness_status": detail_status,
        }
        if context is not None:
            context.known_index.remember(rec)
        results.append(rec)
    meta = {
        "status_code": last_status,
        "bytes": total_bytes,
        "pages": pages,
        "raw_count": len(raw_jobs),
        "details_fetched": details_fetched,
        "details_skipped_known": details_skipped_known,
    }
    return results, meta


def _fetch_jsonld_board(
    board: dict[str, Any],
    limiter: AtsLimiter,
    _max_details: int,
    context: IngestContext | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    resp = limiter.get(board["url"])
    default_company = str(board.get("company") or board["id"])
    default_location = str(board.get("defaultLocation") or "")
    postings = extract_jsonld_job_postings(
        resp.text,
        page_url=resp.url,
        default_company=default_company,
        default_location=default_location,
    )
    heading, body_text = readability_extract(resp.text)
    heading_closed = has_heading_closure_phrase(heading)

    filtered: list[dict[str, Any]] = []
    for p in postings:
        if _url_host_blocked(str(p.get("apply_url") or ""), limiter) or _is_stale_raw_date(
            p.get("posted_at"), context
        ):
            continue
        p["source_id"] = board["id"]
        p["liveness_status"] = resp.status_code
        p["heading_closed_phrase"] = heading_closed
        if context is not None:
            context.known_index.remember(p)
        filtered.append(p)

    meta = {
        "status_code": resp.status_code,
        "bytes": len(resp.content),
        "jsonld_count": len(filtered),
        "readability_fallback_chars": len(body_text) if not filtered else 0,
    }
    return filtered, meta


def _fetch_detail_jsonld_or_readability(
    limiter: AtsLimiter,
    detail_url: str,
    *,
    default_company: str = "",
    default_location: str = "",
) -> dict[str, Any]:
    """Fetch an HTML job detail page and extract Schema.org JobPosting or Readability fallback."""
    resp = limiter.get(detail_url)
    if resp.status_code != 200:
        return {"status_code": resp.status_code, "description": "", "posting": None}
    postings = extract_jsonld_job_postings(
        resp.text,
        page_url=resp.url,
        default_company=default_company,
        default_location=default_location,
    )
    heading, body_text = readability_extract(resp.text)
    if postings:
        jp = dict(postings[0])
        jp["liveness_status"] = resp.status_code
        jp["heading_closed_phrase"] = has_heading_closure_phrase(heading)
        return {"status_code": resp.status_code, "description": str(jp.get("description") or ""), "posting": jp}
    return {
        "status_code": resp.status_code,
        "description": body_text,
        "heading": heading,
        "heading_closed_phrase": has_heading_closure_phrase(heading),
        "posting": None,
    }


def _fetch_workingstudentjobs_board(
    board: dict[str, Any],
    limiter: AtsLimiter,
    max_details: int,
    context: IngestContext | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    urls = [str(u) for u in (board.get("urls") or [board["url"]])]
    eff_max_details = int(board.get("maxDetails", max_details))
    max_pages = int(board.get("maxPages", 10))
    feed_max_bytes = _board_max_bytes(board)

    raw_items: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    total_bytes = 0
    pages_fetched = 0
    last_status = 200

    for seed_url in urls:
        next_url: str | None = seed_url
        page_idx = 0
        while next_url and page_idx < max_pages:
            resp = limiter.get(next_url, max_bytes=feed_max_bytes)
            last_status = resp.status_code
            total_bytes += len(resp.content)
            pages_fetched += 1
            page_idx += 1
            payload = json.loads(resp.text)
            batch = payload.get("data", []) if isinstance(payload, dict) else []
            if not isinstance(batch, list) or not batch:
                break
            for item in batch:
                dedup_token = str(item.get("slug") or item.get("id") or "")
                if dedup_token and dedup_token in seen_ids:
                    continue
                if dedup_token:
                    seen_ids.add(dedup_token)
                raw_items.append(item)
            links = payload.get("links") if isinstance(payload, dict) else None
            raw_next = links.get("next") if isinstance(links, dict) else None
            next_url = _resolve_url(resp.url, str(raw_next)) if raw_next else None

    details_fetched = 0
    details_skipped_known = 0
    skipped_stale = 0
    results: list[dict[str, Any]] = []

    for item in raw_items:
        title = normalize_text(str(item.get("title") or ""))
        slug = str(item.get("slug") or item.get("id") or "")
        ext_id = str(item.get("id") or slug)
        comp_raw = item.get("company")
        company = (
            normalize_text(str(comp_raw.get("name") or comp_raw.get("company_name") or ""))
            if isinstance(comp_raw, dict)
            else normalize_text(str(comp_raw or ""))
        ) or str(board.get("company") or "WorkingStudentJobs")

        loc_raw = item.get("location")
        if isinstance(loc_raw, dict):
            loc_str = _join_non_empty(
                [loc_raw.get("city"), loc_raw.get("state"), loc_raw.get("country")]
            )
        else:
            loc_str = _join_non_empty(loc_raw)
        working_mode = _join_non_empty(item.get("working_mode"))
        if working_mode and working_mode.lower() not in loc_str.lower():
            loc_str = f"{loc_str}, {working_mode}".strip(", ")

        listing_rel = str(item.get("url") or (f"/jobs/{slug}" if slug else ""))
        listing_url = _resolve_url("https://workingstudentjobs.de", listing_rel)
        apply_rel = str(item.get("apply_url") or listing_url)
        apply_url = _resolve_url("https://workingstudentjobs.de", apply_rel)
        if not title or not listing_url:
            continue

        posted_at = item.get("posted_at") or item.get("first_seen_at")
        skip_reason = _should_skip_before_detail(
            limiter=limiter,
            context=context,
            source_id=str(board["id"]),
            external_id=ext_id,
            apply_url=apply_url,
            listing_url=listing_url,
            company=company,
            title=title,
            loc_text=loc_str,
            posted_at=posted_at,
            require_preliminary=True,
        )
        if skip_reason == "already_known":
            details_skipped_known += 1
            continue
        if skip_reason == "stale_posted_day":
            skipped_stale += 1
            continue
        if skip_reason is not None:
            continue

        if details_fetched >= eff_max_details:
            continue
        detail = _fetch_detail_jsonld_or_readability(
            limiter,
            listing_url,
            default_company=company,
            default_location=loc_str,
        )
        details_fetched += 1
        desc = normalize_text(str(detail.get("description") or ""))
        jp = detail.get("posting")
        valid_through = item.get("expires_at")
        emp_type = _join_non_empty(item.get("types"))
        if isinstance(jp, dict):
            jp_apply = normalize_text(str(jp.get("apply_url") or ""))
            if jp_apply and not _url_host_blocked(jp_apply, limiter) and apply_url == listing_url:
                apply_url = jp_apply
            posted_at = jp.get("posted_at") or posted_at
            valid_through = jp.get("valid_through") or valid_through
            emp_type = jp.get("employment_type") or emp_type
            loc_str = jp.get("location") or loc_str
            company = jp.get("company") or company

        if _url_host_blocked(apply_url, limiter) or _is_stale_raw_date(posted_at, context):
            continue
        if not desc:
            continue

        rec = {
            "source_id": board["id"],
            "external_id": ext_id,
            "title": title,
            "company": company,
            "location": loc_str,
            "remote": ("remote" in loc_str.lower() or "remote" in working_mode.lower()),
            "employment_type": emp_type or "Werkstudent",
            "description": desc,
            "skills": _join_non_empty(item.get("skills")),
            "posted_at": posted_at,
            "valid_through": valid_through,
            "apply_url": apply_url,
            "listing_url": listing_url,
            "origin": "workingstudentjobs",
            "liveness_status": detail.get("status_code", last_status),
            "heading_closed_phrase": bool(detail.get("heading_closed_phrase")),
        }
        if context is not None:
            context.known_index.remember(rec)
        results.append(rec)

    meta = {
        "status_code": last_status,
        "bytes": total_bytes,
        "pages": pages_fetched,
        "raw_count": len(raw_items),
        "details_fetched": details_fetched,
        "details_skipped_known": details_skipped_known,
        "skipped_stale": skipped_stale,
    }
    return results, meta


def _fetch_germantechjobs_board(
    board: dict[str, Any],
    limiter: AtsLimiter,
    max_details: int,
    context: IngestContext | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    resp = limiter.get(board["url"], max_bytes=_board_max_bytes(board))
    payload = json.loads(resp.text)
    raw_items = (
        payload
        if isinstance(payload, list)
        else (payload.get("jobs") or payload.get("data") or [] if isinstance(payload, dict) else [])
    )
    detail_base = str(board.get("detailBaseUrl") or "https://germantechjobs.de/api/job/")
    eff_max_details = int(board.get("maxDetails", max_details))

    details_fetched = 0
    details_skipped_known = 0
    skipped_blocked_redirects = 0
    skipped_stale = 0
    results: list[dict[str, Any]] = []

    for item in raw_items:
        title = normalize_text(str(item.get("name") or item.get("title") or ""))
        company = normalize_text(str(item.get("company") or ""))
        ext_id = str(item.get("_id") or item.get("id") or "")
        job_slug = str(item.get("jobUrl") or ext_id)
        listing_url = f"https://germantechjobs.de/jobs/{job_slug}"
        redirect_url = normalize_text(str(item.get("redirectJobUrl") or ""))
        if redirect_url and _url_host_blocked(redirect_url, limiter):
            skipped_blocked_redirects += 1
            continue
        apply_url = redirect_url or listing_url

        city = normalize_text(str(item.get("actualCity") or item.get("cityCategory") or ""))
        postal = normalize_text(str(item.get("postalCode") or ""))
        workplace = normalize_text(str(item.get("workplace") or ""))
        remote_type = normalize_text(str(item.get("remoteType") or ""))
        is_remote = (
            "remote" in remote_type.lower()
            or "remote" in workplace.lower()
            or "hybrid" in workplace.lower()
        )
        loc_parts = [p for p in (postal, city, "Germany", remote_type, workplace) if p]
        location = ", ".join(dict.fromkeys(loc_parts))
        posted_at = item.get("activeFrom") or item.get("createdAt")
        if not title or not ext_id:
            continue

        skip_reason = _should_skip_before_detail(
            limiter=limiter,
            context=context,
            source_id=str(board["id"]),
            external_id=ext_id,
            apply_url=apply_url,
            listing_url=listing_url,
            company=company,
            title=title,
            loc_text=location,
            posted_at=posted_at,
            require_preliminary=True,
        )
        if skip_reason == "already_known":
            details_skipped_known += 1
            continue
        if skip_reason == "stale_posted_day":
            skipped_stale += 1
            continue
        if skip_reason is not None:
            continue

        if details_fetched >= eff_max_details:
            continue
        detail_resp = limiter.get(f"{detail_base.rstrip('/')}/{ext_id}")
        details_fetched += 1
        if detail_resp.status_code != 200:
            continue
        detail = json.loads(detail_resp.text)
        if isinstance(detail, dict):
            detail_redir = normalize_text(str(detail.get("redirectJobUrl") or ""))
            if detail_redir and _url_host_blocked(detail_redir, limiter):
                skipped_blocked_redirects += 1
                continue
            if detail_redir:
                apply_url = detail_redir
            desc_parts = [
                html_to_text(str(detail.get(field_name) or ""))
                for field_name in (
                    "description",
                    "responsibilitiesTextArea",
                    "requirementsMustTextArea",
                    "requirementsNiceToHaveTextArea",
                )
            ]
            desc = normalize_text(" ".join(p for p in desc_parts if p))
        else:
            desc = ""

        if not desc:
            continue
        rec = {
            "source_id": board["id"],
            "external_id": ext_id,
            "title": title,
            "company": company or "Unknown Company",
            "location": location,
            "remote": is_remote,
            "employment_type": _join_non_empty(item.get("jobType")),
            "description": desc,
            "skills": _join_non_empty(item.get("technologies")),
            "posted_at": posted_at,
            "valid_through": None,
            "apply_url": apply_url,
            "listing_url": listing_url,
            "origin": "germantechjobs",
            "liveness_status": detail_resp.status_code,
        }
        if context is not None:
            context.known_index.remember(rec)
        results.append(rec)

    meta = {
        "status_code": resp.status_code,
        "bytes": len(resp.content),
        "raw_count": len(raw_items),
        "details_fetched": details_fetched,
        "details_skipped_known": details_skipped_known,
        "skipped_blocked_redirects": skipped_blocked_redirects,
        "skipped_stale": skipped_stale,
    }
    return results, meta


def _fetch_4dayweek_board(
    board: dict[str, Any],
    limiter: AtsLimiter,
    _max_details: int,
    context: IngestContext | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    base_url = str(board["url"])
    max_pages = int(board.get("maxPages", 5))
    feed_max_bytes = _board_max_bytes(board)

    raw_count = 0
    total_bytes = 0
    pages = 0
    last_status = 200
    skipped_stale = 0
    results: list[dict[str, Any]] = []

    for page in range(1, max_pages + 1):
        page_url = _set_query_params(base_url, {"page": str(page)})
        resp = limiter.get(page_url, max_bytes=feed_max_bytes)
        last_status = resp.status_code
        total_bytes += len(resp.content)
        pages += 1
        payload = json.loads(resp.text)
        if isinstance(payload, dict):
            batch = payload.get("data")
            if batch is None:
                batch = payload.get("jobs", [])
        elif isinstance(payload, list):
            batch = payload
        else:
            batch = []
        if not isinstance(batch, list) or not batch:
            break
        raw_count += len(batch)

        page_dates_seen = 0
        page_dates_fresh = 0
        for item in batch:
            if not isinstance(item, dict):
                continue
            title = normalize_text(str(item.get("title") or ""))
            comp_raw = item.get("company")
            company = normalize_text(
                str(
                    item.get("company_name")
                    or (comp_raw.get("name") if isinstance(comp_raw, dict) else comp_raw)
                    or ""
                )
            )
            apply_url = normalize_text(str(item.get("apply_url") or item.get("url") or ""))
            listing_url = normalize_text(str(item.get("url") or apply_url))
            if not title or not apply_url or _url_host_blocked(apply_url, limiter):
                continue

            posted_at = item.get("posted_at") or item.get("published_at") or item.get("created_at")
            if posted_at is not None:
                _norm, pday = normalize_posted_at(posted_at, tz_name=context.tz_name if context else DEFAULT_TIMEZONE)
                if pday:
                    page_dates_seen += 1
                    if context and context.cutoff_day and pday < context.cutoff_day:
                        skipped_stale += 1
                        continue
                    page_dates_fresh += 1

            loc_tokens: list[Any] = [item.get("location"), item.get("country"), item.get("work_arrangement")]
            for loc_entry in item.get("locations") or []:
                if isinstance(loc_entry, dict):
                    loc_tokens.extend(
                        [loc_entry.get("city"), loc_entry.get("country"), loc_entry.get("work_arrangement")]
                    )
                elif loc_entry:
                    loc_tokens.append(loc_entry)
            loc_str = _join_non_empty(loc_tokens)

            emp_parts = [
                _join_non_empty(item.get("schedule_type")),
                _join_non_empty(item.get("employment_type")),
            ]
            hrs_min = item.get("hours_per_week_min")
            hrs_max = item.get("hours_per_week_max")
            if hrs_min or hrs_max:
                emp_parts.append(f"{hrs_min or ''}-{hrs_max or ''}h/week".strip("-"))

            skill_tokens: list[Any] = []
            for sk_field in ("skills", "stack", "tools", "tags"):
                raw_sk = item.get(sk_field)
                if isinstance(raw_sk, list):
                    for sk_entry in raw_sk:
                        skill_tokens.append(
                            sk_entry.get("name") if isinstance(sk_entry, dict) else sk_entry
                        )
                elif raw_sk:
                    skill_tokens.append(raw_sk)

            desc = html_to_text(str(item.get("description") or ""))
            rec = {
                "source_id": board["id"],
                "external_id": str(item.get("id") or item.get("slug") or apply_url),
                "title": title,
                "company": company or "Unknown Company",
                "location": loc_str or "Germany",
                "remote": "remote" in loc_str.lower(),
                "employment_type": normalize_text(" ".join(p for p in emp_parts if p)),
                "description": desc,
                "skills": _join_non_empty(skill_tokens),
                "posted_at": posted_at,
                "valid_through": None,
                "apply_url": apply_url,
                "listing_url": listing_url,
                "origin": "4dayweek",
                "liveness_status": last_status,
            }
            if context is not None:
                context.known_index.remember(rec)
            results.append(rec)

        # 4dayweek.io orders descending by posted_at cleanly.
        if (isinstance(payload, dict) and payload.get("has_more") is False) or (
            page_dates_seen > 0 and page_dates_fresh == 0
        ):
            break

    meta = {
        "status_code": last_status,
        "bytes": total_bytes,
        "pages": pages,
        "raw_count": raw_count,
        "skipped_stale": skipped_stale,
    }
    return results, meta


def _fetch_backinjob_board(
    board: dict[str, Any],
    limiter: AtsLimiter,
    max_details: int,
    context: IngestContext | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    urls = [str(u) for u in (board.get("urls") or [board["url"]])]
    eff_max_details = int(board.get("maxDetails", max_details))
    feed_max_bytes = _board_max_bytes(board)

    rss_items: list[dict[str, str]] = []
    seen_links: set[str] = set()
    total_bytes = 0
    last_status = 200

    for feed_url in urls:
        resp = limiter.get(feed_url, max_bytes=feed_max_bytes)
        last_status = resp.status_code
        total_bytes += len(resp.content)
        for item in _parse_rss_feed(resp.text):
            link = normalize_text(item.get("link") or "")
            if link and link not in seen_links:
                seen_links.add(link)
                rss_items.append(item)

    details_fetched = 0
    details_skipped_known = 0
    skipped_stale = 0
    results: list[dict[str, Any]] = []

    for item in rss_items:
        title = normalize_text(item.get("title") or "")
        link = normalize_text(item.get("link") or "")
        ext_id = normalize_text(item.get("guid") or link)
        posted_at = item.get("pubdate") or item.get("published") or item.get("updated")
        company = normalize_text(item.get("creator") or item.get("author") or "")
        snippet = html_to_text(item.get("description") or "")
        if not title or not link:
            continue

        skip_reason = _should_skip_before_detail(
            limiter=limiter,
            context=context,
            source_id=str(board["id"]),
            external_id=ext_id,
            apply_url=link,
            listing_url=link,
            company=company,
            title=title,
            loc_text=f"{title} {snippet} {item.get('category', '')}",
            posted_at=posted_at,
            require_preliminary=True,
        )
        if skip_reason == "already_known":
            details_skipped_known += 1
            continue
        if skip_reason == "stale_posted_day":
            skipped_stale += 1
            continue
        if skip_reason is not None:
            continue

        if details_fetched >= eff_max_details:
            continue
        detail = _fetch_detail_jsonld_or_readability(
            limiter,
            link,
            default_company=company or "Backinjob Employer",
            default_location="",
        )
        details_fetched += 1
        desc = normalize_text(str(detail.get("description") or ""))
        jp = detail.get("posting")
        loc_str = ""
        emp_type = ""
        valid_through = None
        is_remote = "remote" in f"{title} {desc}".lower()
        apply_url = link
        if isinstance(jp, dict):
            company = str(jp.get("company") or company or "Backinjob Employer")
            loc_str = str(jp.get("location") or "")
            emp_type = str(jp.get("employment_type") or "")
            valid_through = jp.get("valid_through")
            posted_at = jp.get("posted_at") or posted_at
            is_remote = bool(jp.get("remote")) or is_remote
            jp_apply = normalize_text(str(jp.get("apply_url") or ""))
            if jp_apply and not _url_host_blocked(jp_apply, limiter):
                apply_url = jp_apply

        if _url_host_blocked(apply_url, limiter) or _is_stale_raw_date(posted_at, context):
            continue
        if not desc:
            continue

        rec = {
            "source_id": board["id"],
            "external_id": ext_id,
            "title": title,
            "company": company or "Backinjob Employer",
            "location": loc_str,
            "remote": is_remote,
            "employment_type": emp_type,
            "description": desc,
            "skills": normalize_text(item.get("category") or ""),
            "posted_at": posted_at,
            "valid_through": valid_through,
            "apply_url": apply_url,
            "listing_url": link,
            "origin": "backinjob",
            "liveness_status": detail.get("status_code", last_status),
            "heading_closed_phrase": bool(detail.get("heading_closed_phrase")),
        }
        if context is not None:
            context.known_index.remember(rec)
        results.append(rec)

    meta = {
        "status_code": last_status,
        "bytes": total_bytes,
        "raw_count": len(rss_items),
        "details_fetched": details_fetched,
        "details_skipped_known": details_skipped_known,
        "skipped_stale": skipped_stale,
    }
    return results, meta


def _fetch_arbeitnow_board(
    board: dict[str, Any],
    limiter: AtsLimiter,
    _max_details: int,
    context: IngestContext | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    max_pages = int(board.get("maxPages", 5))
    feed_max_bytes = _board_max_bytes(board)

    next_url: str | None = str(board["url"])
    pages = 0
    total_bytes = 0
    raw_count = 0
    last_status = 200
    skipped_stale = 0
    results: list[dict[str, Any]] = []

    while next_url and pages < max_pages:
        resp = limiter.get(next_url, max_bytes=feed_max_bytes)
        last_status = resp.status_code
        total_bytes += len(resp.content)
        pages += 1
        payload = json.loads(resp.text)
        batch = payload.get("data", []) if isinstance(payload, dict) else []
        if not isinstance(batch, list) or not batch:
            break
        raw_count += len(batch)

        for item in batch:
            title = normalize_text(str(item.get("title") or ""))
            company = normalize_text(str(item.get("company_name") or ""))
            apply_url = normalize_text(str(item.get("url") or ""))
            posted_at = item.get("created_at")
            if not title or not apply_url or _url_host_blocked(apply_url, limiter):
                continue
            if _is_stale_raw_date(posted_at, context):
                skipped_stale += 1
                continue
            location = normalize_text(str(item.get("location") or ""))
            is_remote = bool(item.get("remote")) or "remote" in location.lower()
            if is_remote and "remote" not in location.lower():
                location = f"Remote, {location}".strip(", ")
            rec = {
                "source_id": board["id"],
                "external_id": str(item.get("slug") or apply_url),
                "title": title,
                "company": company or "Unknown Company",
                "location": location,
                "remote": is_remote,
                "employment_type": _join_non_empty(item.get("job_types")),
                "description": html_to_text(str(item.get("description") or "")),
                "skills": _join_non_empty(item.get("tags")),
                "posted_at": posted_at,
                "valid_through": None,
                "apply_url": apply_url,
                "listing_url": apply_url,
                "origin": "arbeitnow",
                "liveness_status": last_status,
            }
            if context is not None:
                context.known_index.remember(rec)
            results.append(rec)

        # Arbeitnow pages are NOT strictly date-sorted: never early-stop on stale dates,
        # advance cleanly via links.next up to maxPages.
        links = payload.get("links") if isinstance(payload, dict) else None
        raw_next = links.get("next") if isinstance(links, dict) else None
        next_url = _resolve_url(resp.url, str(raw_next)) if raw_next else None

    meta = {
        "status_code": last_status,
        "bytes": total_bytes,
        "pages": pages,
        "raw_count": raw_count,
        "skipped_stale": skipped_stale,
    }
    return results, meta


def _fetch_himalayas_board(
    board: dict[str, Any],
    limiter: AtsLimiter,
    _max_details: int,
    context: IngestContext | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    base_url = str(board["url"])
    page_limit = int(board.get("pageLimit", 100))
    max_pages = int(board.get("maxPages", 5))
    feed_max_bytes = _board_max_bytes(board)

    offset = 0
    pages = 0
    total_bytes = 0
    raw_count = 0
    last_status = 200
    skipped_stale = 0
    results: list[dict[str, Any]] = []

    while pages < max_pages:
        page_url = _set_query_params(base_url, {"limit": str(page_limit), "offset": str(offset)})
        resp = limiter.get(page_url, max_bytes=feed_max_bytes)
        last_status = resp.status_code
        total_bytes += len(resp.content)
        pages += 1
        payload = json.loads(resp.text)
        batch = payload.get("jobs", []) if isinstance(payload, dict) else []
        if not isinstance(batch, list) or not batch:
            break
        raw_count += len(batch)

        for item in batch:
            title = normalize_text(str(item.get("title") or ""))
            company = normalize_text(str(item.get("companyName") or ""))
            apply_url = normalize_text(str(item.get("applicationLink") or item.get("guid") or ""))
            listing_url = normalize_text(str(item.get("guid") or apply_url))
            posted_at = item.get("pubDate")
            if not title or not apply_url or _url_host_blocked(apply_url, limiter):
                continue
            if _is_stale_raw_date(posted_at, context):
                skipped_stale += 1
                continue
            loc_str = _join_non_empty(item.get("locationRestrictions")) or "Remote"
            if "remote" not in loc_str.lower():
                loc_str = f"Remote, {loc_str}"
            vt_norm, _vt_day = normalize_posted_at(item.get("expiryDate"))
            rec = {
                "source_id": board["id"],
                "external_id": str(item.get("guid") or apply_url),
                "title": title,
                "company": company or "Unknown Company",
                "location": loc_str,
                "remote": True,
                "employment_type": _join_non_empty(item.get("employmentType")),
                "description": html_to_text(str(item.get("description") or "")),
                "skills": _join_non_empty(item.get("categories")),
                "posted_at": posted_at,
                "valid_through": vt_norm,
                "apply_url": apply_url,
                "listing_url": listing_url,
                "origin": "himalayas",
                "liveness_status": last_status,
            }
            if context is not None:
                context.known_index.remember(rec)
            results.append(rec)

        total_count = int(payload.get("totalCount") or 0) if isinstance(payload, dict) else 0
        offset += len(batch)
        if total_count and offset >= total_count:
            break

    meta = {
        "status_code": last_status,
        "bytes": total_bytes,
        "pages": pages,
        "raw_count": raw_count,
        "skipped_stale": skipped_stale,
    }
    return results, meta


def _fetch_jobicy_board(
    board: dict[str, Any],
    limiter: AtsLimiter,
    _max_details: int,
    context: IngestContext | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    resp = limiter.get(board["url"], max_bytes=_board_max_bytes(board))
    payload = json.loads(resp.text)
    raw_items = payload.get("jobs", []) if isinstance(payload, dict) else []
    skipped_stale = 0
    results: list[dict[str, Any]] = []

    for item in raw_items:
        title = normalize_text(str(item.get("jobTitle") or ""))
        company = normalize_text(str(item.get("companyName") or ""))
        apply_url = normalize_text(str(item.get("url") or ""))
        posted_at = item.get("pubDate")
        if not title or not apply_url or _url_host_blocked(apply_url, limiter):
            continue
        if _is_stale_raw_date(posted_at, context):
            skipped_stale += 1
            continue
        geo = _join_non_empty(item.get("jobGeo"))
        loc_str = f"Remote, {geo}".strip(", ") if geo else "Remote"
        rec = {
            "source_id": board["id"],
            "external_id": str(item.get("id") or apply_url),
            "title": title,
            "company": company or "Unknown Company",
            "location": loc_str,
            "remote": True,
            "employment_type": _join_non_empty(item.get("jobType")),
            "description": html_to_text(str(item.get("jobDescription") or item.get("jobExcerpt") or "")),
            "skills": _join_non_empty(item.get("jobIndustry")),
            "posted_at": posted_at,
            "valid_through": None,
            "apply_url": apply_url,
            "listing_url": apply_url,
            "origin": "jobicy",
            "liveness_status": resp.status_code,
        }
        if context is not None:
            context.known_index.remember(rec)
        results.append(rec)

    meta = {
        "status_code": resp.status_code,
        "bytes": len(resp.content),
        "raw_count": len(raw_items),
        "skipped_stale": skipped_stale,
    }
    return results, meta


def _fetch_remoteok_board(
    board: dict[str, Any],
    limiter: AtsLimiter,
    _max_details: int,
    context: IngestContext | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    resp = limiter.get(board["url"], max_bytes=_board_max_bytes(board))
    payload = json.loads(resp.text)
    raw_items = [
        item
        for item in (payload if isinstance(payload, list) else [])
        if isinstance(item, dict) and (item.get("position") or item.get("title"))
    ]
    skipped_stale = 0
    results: list[dict[str, Any]] = []

    for item in raw_items:
        title = normalize_text(str(item.get("position") or item.get("title") or ""))
        company = normalize_text(str(item.get("company") or ""))
        listing_url = normalize_text(str(item.get("url") or ""))
        apply_url = normalize_text(str(item.get("apply_url") or listing_url))
        posted_at = item.get("epoch") or item.get("date")
        if not title or not apply_url or _url_host_blocked(apply_url, limiter):
            continue
        if _is_stale_raw_date(posted_at, context):
            skipped_stale += 1
            continue
        loc_str = normalize_text(str(item.get("location") or "")) or "Remote"
        if "remote" not in loc_str.lower():
            loc_str = f"Remote, {loc_str}"
        rec = {
            "source_id": board["id"],
            "external_id": str(item.get("id") or item.get("slug") or apply_url),
            "title": title,
            "company": company or "Unknown Company",
            "location": loc_str,
            "remote": True,
            "employment_type": "",
            "description": html_to_text(str(item.get("description") or "")),
            "skills": _join_non_empty(item.get("tags")),
            "posted_at": posted_at,
            "valid_through": None,
            "apply_url": apply_url,
            "listing_url": listing_url or apply_url,
            "origin": "remoteok",
            "liveness_status": resp.status_code,
        }
        if context is not None:
            context.known_index.remember(rec)
        results.append(rec)

    meta = {
        "status_code": resp.status_code,
        "bytes": len(resp.content),
        "raw_count": len(raw_items),
        "skipped_stale": skipped_stale,
    }
    return results, meta


def _fetch_weworkremotely_board(
    board: dict[str, Any],
    limiter: AtsLimiter,
    _max_details: int,
    context: IngestContext | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    resp = limiter.get(board["url"], max_bytes=_board_max_bytes(board))
    rss_items = _parse_rss_feed(resp.text)
    skipped_stale = 0
    results: list[dict[str, Any]] = []

    for item in rss_items:
        raw_title = normalize_text(item.get("title") or "")
        company = normalize_text(item.get("author") or item.get("creator") or "")
        title = raw_title
        if not company and ": " in raw_title:
            comp_part, role_part = raw_title.split(": ", 1)
            if comp_part and role_part:
                company = normalize_text(comp_part)
                title = normalize_text(role_part)
        apply_url = normalize_text(item.get("link") or item.get("guid") or "")
        posted_at = item.get("pubdate") or item.get("published")
        if not title or not apply_url or _url_host_blocked(apply_url, limiter):
            continue
        if _is_stale_raw_date(posted_at, context):
            skipped_stale += 1
            continue
        loc_str = _join_non_empty([item.get("country"), item.get("state"), item.get("region")]) or "Remote"
        if "remote" not in loc_str.lower():
            loc_str = f"Remote, {loc_str}"
        rec = {
            "source_id": board["id"],
            "external_id": normalize_text(item.get("guid") or apply_url),
            "title": title,
            "company": company or "WeWorkRemotely Employer",
            "location": loc_str,
            "remote": True,
            "employment_type": normalize_text(item.get("type") or ""),
            "description": html_to_text(item.get("description") or ""),
            "skills": _join_non_empty([item.get("skills"), item.get("category")]),
            "posted_at": posted_at,
            "valid_through": normalize_text(item.get("expires_at") or "") or None,
            "apply_url": apply_url,
            "listing_url": apply_url,
            "origin": "weworkremotely",
            "liveness_status": resp.status_code,
        }
        if context is not None:
            context.known_index.remember(rec)
        results.append(rec)

    meta = {
        "status_code": resp.status_code,
        "bytes": len(resp.content),
        "raw_count": len(rss_items),
        "skipped_stale": skipped_stale,
    }
    return results, meta


def _fetch_workingnomads_board(
    board: dict[str, Any],
    limiter: AtsLimiter,
    _max_details: int,
    context: IngestContext | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    resp = limiter.get(board["url"], max_bytes=_board_max_bytes(board))
    payload = json.loads(resp.text)
    raw_items = payload if isinstance(payload, list) else (payload.get("jobs", []) if isinstance(payload, dict) else [])
    skipped_stale = 0
    results: list[dict[str, Any]] = []

    for item in raw_items:
        title = normalize_text(str(item.get("title") or ""))
        company = normalize_text(str(item.get("company_name") or item.get("company") or ""))
        apply_url = normalize_text(str(item.get("url") or ""))
        posted_at = item.get("pub_date") or item.get("published_at")
        if not title or not apply_url or _url_host_blocked(apply_url, limiter):
            continue
        if _is_stale_raw_date(posted_at, context):
            skipped_stale += 1
            continue
        loc_str = normalize_text(str(item.get("location") or "")) or "Remote"
        if "remote" not in loc_str.lower():
            loc_str = f"Remote, {loc_str}"
        rec = {
            "source_id": board["id"],
            "external_id": apply_url,
            "title": title,
            "company": company or "Unknown Company",
            "location": loc_str,
            "remote": True,
            "employment_type": "",
            "description": html_to_text(str(item.get("description") or "")),
            "skills": _join_non_empty([item.get("tags"), item.get("category_name")]),
            "posted_at": posted_at,
            "valid_through": None,
            "apply_url": apply_url,
            "listing_url": apply_url,
            "origin": "workingnomads",
            "liveness_status": resp.status_code,
        }
        if context is not None:
            context.known_index.remember(rec)
        results.append(rec)

    meta = {
        "status_code": resp.status_code,
        "bytes": len(resp.content),
        "raw_count": len(raw_items),
        "skipped_stale": skipped_stale,
    }
    return results, meta


def _fetch_remotive_board(
    board: dict[str, Any],
    limiter: AtsLimiter,
    _max_details: int,
    context: IngestContext | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    max_daily = int(board.get("maxDailyRequests", 4))
    quota_key = str(board.get("quotaKey") or "remotive")
    if context is not None and context.conn is not None:
        if not consume_daily_source_quota(
            context.conn,
            quota_key,
            max_requests_per_day=max_daily,
            tz_name=context.tz_name,
        ):
            return [], {
                "skipped_daily_quota": True,
                "max_daily_requests": max_daily,
                "raw_count": 0,
            }

    resp = limiter.get(board["url"], max_bytes=_board_max_bytes(board))
    payload = json.loads(resp.text)
    raw_items = payload.get("jobs", []) if isinstance(payload, dict) else []
    skipped_stale = 0
    results: list[dict[str, Any]] = []

    for item in raw_items:
        title = normalize_text(str(item.get("title") or ""))
        company = normalize_text(str(item.get("company_name") or ""))
        apply_url = normalize_text(str(item.get("url") or ""))
        posted_at = item.get("publication_date")
        if not title or not apply_url or _url_host_blocked(apply_url, limiter):
            continue
        if _is_stale_raw_date(posted_at, context):
            skipped_stale += 1
            continue
        loc_raw = normalize_text(str(item.get("candidate_required_location") or "")) or "Remote"
        loc_str = f"Remote, {loc_raw}" if "remote" not in loc_raw.lower() else loc_raw
        rec = {
            "source_id": board["id"],
            "external_id": str(item.get("id") or apply_url),
            "title": title,
            "company": company or "Unknown Company",
            "location": loc_str,
            "remote": True,
            "employment_type": normalize_text(str(item.get("job_type") or "")),
            "description": html_to_text(str(item.get("description") or "")),
            "skills": _join_non_empty([item.get("tags"), item.get("category")]),
            "posted_at": posted_at,
            "valid_through": None,
            "apply_url": apply_url,
            "listing_url": apply_url,
            "origin": "remotive",
            "liveness_status": resp.status_code,
        }
        if context is not None:
            context.known_index.remember(rec)
        results.append(rec)

    meta = {
        "status_code": resp.status_code,
        "bytes": len(resp.content),
        "raw_count": len(raw_items),
        "skipped_stale": skipped_stale,
    }
    return results, meta


_BUND_FIELD_RE: Final[re.Pattern[str]] = re.compile(
    r"(?i)\b(Arbeitgeber|Ort|Bewerbungsfrist)\s*:\s*([^;\n]+?)(?=(?:\s+(?:Arbeitgeber|Ort|Bewerbungsfrist)\s*:)|$)"
)


def _fetch_bund_board(
    board: dict[str, Any],
    limiter: AtsLimiter,
    max_details: int,
    context: IngestContext | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    # Explicitly assert robots rule (never hit /Content/DE/Stellen/Suche/, enforce 30s Crawl-delay)
    limiter.assert_allowed_url(str(board["url"]))
    resp = limiter.get(board["url"], max_bytes=_board_max_bytes(board))
    rss_items = _parse_rss_feed(resp.text)
    eff_max_details = int(board.get("maxDetails", min(max_details, 4)))

    details_fetched = 0
    details_skipped_known = 0
    skipped_stale = 0
    results: list[dict[str, Any]] = []

    for item in rss_items:
        title = normalize_text(item.get("title") or "")
        raw_link = normalize_text(item.get("link") or "")
        link = urlunsplit(urlsplit(raw_link)._replace(fragment="")) if raw_link else ""
        ext_id = normalize_text(item.get("guid") or link)
        posted_at = item.get("pubdate") or item.get("published")
        snippet = html_to_text(item.get("description") or "")

        fields = {m.group(1).lower(): normalize_text(m.group(2)) for m in _BUND_FIELD_RE.finditer(snippet)}
        company = fields.get("arbeitgeber") or str(board.get("company") or "Bund.de")
        ort = fields.get("ort") or ""
        loc_str = f"{ort}, Germany".strip(", ") if ort else "Germany"
        valid_through = fields.get("bewerbungsfrist") or None
        if not title or not link:
            continue
        if valid_through and is_valid_through_expired(valid_through):
            continue

        skip_reason = _should_skip_before_detail(
            limiter=limiter,
            context=context,
            source_id=str(board["id"]),
            external_id=ext_id,
            apply_url=link,
            listing_url=link,
            company=company,
            title=title,
            loc_text=f"{loc_str} {snippet}",
            posted_at=posted_at,
            require_preliminary=True,
        )
        if skip_reason == "already_known":
            details_skipped_known += 1
            continue
        if skip_reason == "stale_posted_day":
            skipped_stale += 1
            continue
        if skip_reason is not None:
            continue

        if details_fetched >= eff_max_details:
            continue
        detail = _fetch_detail_jsonld_or_readability(
            limiter,
            link,
            default_company=company,
            default_location=loc_str,
        )
        details_fetched += 1
        desc = normalize_text(str(detail.get("description") or ""))
        if not desc:
            continue

        rec = {
            "source_id": board["id"],
            "external_id": ext_id,
            "title": title,
            "company": company,
            "location": loc_str,
            "remote": any(k in f"{title} {desc}".lower() for k in ("remote", "homeoffice", "home office", "telearbeit")),
            "employment_type": "",
            "description": desc,
            "skills": normalize_text(item.get("category") or ""),
            "posted_at": posted_at,
            "valid_through": valid_through,
            "apply_url": link,
            "listing_url": link,
            "origin": "bund",
            "liveness_status": detail.get("status_code", resp.status_code),
            "heading_closed_phrase": bool(detail.get("heading_closed_phrase")),
        }
        if context is not None:
            context.known_index.remember(rec)
        results.append(rec)

    meta = {
        "status_code": resp.status_code,
        "bytes": len(resp.content),
        "raw_count": len(rss_items),
        "details_fetched": details_fetched,
        "details_skipped_known": details_skipped_known,
        "skipped_stale": skipped_stale,
    }
    return results, meta


def _fetch_personio_board(
    board: dict[str, Any],
    limiter: AtsLimiter,
    _max_details: int,
    context: IngestContext | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    resp = limiter.get(board["url"], max_bytes=_board_max_bytes(board))
    if resp.status_code != 200:
        return [], {"status_code": resp.status_code, "bytes": len(resp.content), "raw_count": 0}
    try:
        root = lxml_etree.fromstring(resp.content, parser=_XML_SAFE_PARSER)
    except Exception:
        return [], {"status_code": resp.status_code, "bytes": len(resp.content), "raw_count": 0}
    if root is None:
        return [], {"status_code": resp.status_code, "bytes": len(resp.content), "raw_count": 0}

    parts = urlsplit(str(board["url"]))
    host = parts.netloc
    fallback_company = host.split(".")[0].replace("-", " ").title() if host else str(board["id"])
    board_company = str(board.get("company") or fallback_company)
    positions = root.xpath(".//position")
    skipped_stale = 0
    results: list[dict[str, Any]] = []

    def _txt(node: Any, xpath_expr: str) -> str:
        vals = node.xpath(xpath_expr)
        return normalize_text("".join(vals[0].itertext())) if vals else ""

    for pos in positions:
        pid = _txt(pos, "./id")
        title = _txt(pos, "./name")
        if not pid or not title:
            continue
        posted_at = _txt(pos, "./createdAt") or None
        if _is_stale_raw_date(posted_at, context):
            skipped_stale += 1
            continue
        subcompany = _txt(pos, "./subcompany") or board_company
        offices = [_txt(pos, "./office")]
        for extra in pos.xpath("./additionalOffices/office"):
            offices.append(normalize_text(" ".join(extra.itertext())))
        loc_str = ", ".join(dict.fromkeys(o for o in offices if o))
        emp_type = _join_non_empty([_txt(pos, "./employmentType"), _txt(pos, "./schedule")])
        keywords = _txt(pos, "./keywords")
        dept = _txt(pos, "./department")
        skills = _join_non_empty([keywords, dept, _txt(pos, "./occupation")])

        desc_parts: list[str] = []
        for jd in pos.xpath("./jobDescriptions/jobDescription"):
            sec_name = _txt(jd, "./name")
            sec_val_nodes = jd.xpath("./value")
            sec_val = html_to_text("".join(sec_val_nodes[0].itertext())) if sec_val_nodes else ""
            if sec_name and sec_val:
                desc_parts.append(f"{sec_name}: {sec_val}")
            elif sec_val:
                desc_parts.append(sec_val)
        desc = normalize_text(" ".join(desc_parts))

        listing_url = f"https://{host}/job/{pid}" if host else str(board["url"])
        apply_url = f"{listing_url}#apply"
        is_remote = any(
            k in f"{title} {loc_str} {keywords}".lower()
            for k in ("remote", "homeoffice", "home office", "home-office")
        )
        rec = {
            "source_id": board["id"],
            "external_id": pid,
            "title": title,
            "company": subcompany,
            "location": loc_str,
            "remote": is_remote,
            "employment_type": emp_type,
            "description": desc,
            "skills": skills,
            "posted_at": posted_at,
            "valid_through": None,
            "apply_url": apply_url,
            "listing_url": listing_url,
            "origin": "personio",
            "liveness_status": resp.status_code,
        }
        if context is not None:
            context.known_index.remember(rec)
        results.append(rec)

    meta = {
        "status_code": resp.status_code,
        "bytes": len(resp.content),
        "raw_count": len(positions),
        "skipped_stale": skipped_stale,
    }
    return results, meta


def _fetch_workable_board(
    board: dict[str, Any],
    limiter: AtsLimiter,
    _max_details: int,
    context: IngestContext | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    resp = limiter.get(board["url"], max_bytes=_board_max_bytes(board))
    if resp.status_code != 200:
        return [], {"status_code": resp.status_code, "bytes": len(resp.content), "raw_count": 0}
    payload = json.loads(resp.text)
    if not isinstance(payload, dict):
        return [], {"status_code": resp.status_code, "bytes": len(resp.content), "raw_count": 0}

    company = normalize_text(str(payload.get("name") or board.get("company") or board["id"]))
    raw_jobs = payload.get("jobs", []) if isinstance(payload.get("jobs"), list) else []
    skipped_stale = 0
    results: list[dict[str, Any]] = []

    for item in raw_jobs:
        title = normalize_text(str(item.get("title") or ""))
        apply_url = normalize_text(
            str(item.get("application_url") or item.get("url") or item.get("shortlink") or "")
        )
        listing_url = normalize_text(str(item.get("url") or item.get("shortlink") or apply_url))
        posted_at = item.get("published_on") or item.get("created_at")
        if not title or not apply_url or _url_host_blocked(apply_url, limiter):
            continue
        if _is_stale_raw_date(posted_at, context):
            skipped_stale += 1
            continue

        loc_items: list[str] = []
        for lobj in item.get("locations") or []:
            if isinstance(lobj, dict):
                loc_items.append(
                    ", ".join(p for p in (str(lobj.get("city") or ""), str(lobj.get("country") or "")) if p)
                )
        base_loc = ", ".join(p for p in (str(item.get("city") or ""), str(item.get("country") or "")) if p)
        if base_loc and base_loc not in loc_items:
            loc_items.insert(0, base_loc)
        is_remote = bool(item.get("telecommuting")) or any("remote" in l.lower() for l in loc_items)
        if is_remote and not any("remote" in l.lower() for l in loc_items):
            loc_items.insert(0, "Remote")
        loc_str = _join_non_empty(loc_items)

        rec = {
            "source_id": board["id"],
            "external_id": str(item.get("shortcode") or item.get("code") or apply_url),
            "title": title,
            "company": company,
            "location": loc_str,
            "remote": is_remote,
            "employment_type": normalize_text(str(item.get("employment_type") or "")),
            "description": html_to_text(str(item.get("description") or "")),
            "skills": _join_non_empty([item.get("department"), item.get("function"), item.get("industry")]),
            "posted_at": posted_at,
            "valid_through": None,
            "apply_url": apply_url,
            "listing_url": listing_url,
            "origin": "workable",
            "liveness_status": resp.status_code,
        }
        if context is not None:
            context.known_index.remember(rec)
        results.append(rec)

    meta = {
        "status_code": resp.status_code,
        "bytes": len(resp.content),
        "raw_count": len(raw_jobs),
        "skipped_stale": skipped_stale,
    }
    return results, meta


def _fetch_recruitee_board(
    board: dict[str, Any],
    limiter: AtsLimiter,
    _max_details: int,
    context: IngestContext | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    resp = limiter.get(board["url"], max_bytes=_board_max_bytes(board))
    if resp.status_code != 200:
        return [], {"status_code": resp.status_code, "bytes": len(resp.content), "raw_count": 0}
    payload = json.loads(resp.text)
    raw_offers = payload.get("offers", []) if isinstance(payload, dict) else []
    host = urlsplit(str(board["url"])).netloc
    fallback_company = host.split(".")[0].replace("-", " ").title() if host else str(board["id"])
    board_company = str(board.get("company") or fallback_company)
    skipped_stale = 0
    results: list[dict[str, Any]] = []

    for item in raw_offers:
        title = normalize_text(str(item.get("title") or item.get("position") or ""))
        slug = str(item.get("slug") or item.get("id") or "")
        listing_url = normalize_text(
            str(item.get("careers_url") or (f"https://{host}/o/{slug}" if host and slug else ""))
        )
        apply_url = normalize_text(str(item.get("careers_apply_url") or listing_url))
        posted_at = item.get("published_at") or item.get("created_at")
        if not title or not apply_url or _url_host_blocked(apply_url, limiter):
            continue
        if _is_stale_raw_date(posted_at, context):
            skipped_stale += 1
            continue

        loc_str = normalize_text(
            str(item.get("location") or _join_non_empty([item.get("city"), item.get("country")]))
        )
        is_remote = bool(item.get("remote")) or "remote" in loc_str.lower()
        if is_remote and "remote" not in loc_str.lower():
            loc_str = f"Remote, {loc_str}".strip(", ")
        desc = normalize_text(
            " ".join(
                p
                for p in (
                    html_to_text(str(item.get("description") or "")),
                    html_to_text(str(item.get("requirements") or "")),
                )
                if p
            )
        )
        rec = {
            "source_id": board["id"],
            "external_id": str(item.get("id") or slug or apply_url),
            "title": title,
            "company": normalize_text(str(item.get("company_name") or board_company)),
            "location": loc_str,
            "remote": is_remote,
            "employment_type": normalize_text(str(item.get("employment_type_code") or "")),
            "description": desc,
            "skills": _join_non_empty([item.get("department"), item.get("category_code")]),
            "posted_at": posted_at,
            "valid_through": item.get("close_at"),
            "apply_url": apply_url,
            "listing_url": listing_url or apply_url,
            "origin": "recruitee",
            "liveness_status": resp.status_code,
        }
        if context is not None:
            context.known_index.remember(rec)
        results.append(rec)

    meta = {
        "status_code": resp.status_code,
        "bytes": len(resp.content),
        "raw_count": len(raw_offers),
        "skipped_stale": skipped_stale,
    }
    return results, meta


_CDX_DEFAULT_COLLINFO_URL: Final[str] = "https://index.commoncrawl.org/collinfo.json"
_CDX_FALLBACK_INDEX_API: Final[str] = "https://index.commoncrawl.org/CC-MAIN-2026-43-index"
_CDX_DISCOVERY_STATE_ID: Final[str] = "commoncrawl_cdx_discovery"


def _extract_cdx_slug(provider: str, url: str) -> str | None:
    """Extract normalized ATS tenant slug from a Common Crawl CDX URL."""
    parts = urlsplit(url)
    host = parts.netloc.lower().split(":")[0]
    path = parts.path.strip("/")
    slug: str | None = None

    if provider == "personio" and host.endswith(".jobs.personio.de"):
        slug = host[: -len(".jobs.personio.de")].split(".")[-1]
    elif provider == "recruitee" and host.endswith(".recruitee.com"):
        slug = host[: -len(".recruitee.com")].split(".")[-1]
    elif provider == "workable" and host == "apply.workable.com" and path:
        slug = path.split("/", 1)[0].lower()
    elif provider == "greenhouse" and host in ("boards.greenhouse.io", "job-boards.greenhouse.io") and path:
        slug = path.split("/", 1)[0].lower()
    elif provider == "lever" and host == "jobs.lever.co" and path:
        slug = path.split("/", 1)[0].lower()
    elif provider == "ashby" and host == "jobs.ashbyhq.com" and path:
        slug = path.split("/", 1)[0].lower()

    if not slug or slug in _RESERVED_ATS_SLUGS or not _SLUG_RE.match(slug):
        return None
    return slug


def _build_discovered_board(provider: str, slug: str) -> dict[str, Any]:
    """Convert an ATS provider + tenant slug into a polling board configuration."""
    company = slug.replace("-", " ").title()
    bid = f"cdx-{provider}-{slug}"
    if provider == "personio":
        return {"id": bid, "type": "personio", "company": company, "url": f"https://{slug}.jobs.personio.de/xml", "discovered": True}
    if provider == "workable":
        return {
            "id": bid,
            "type": "workable",
            "company": company,
            "url": f"https://apply.workable.com/api/v1/widget/accounts/{slug}?details=true",
            "discovered": True,
        }
    if provider == "recruitee":
        return {"id": bid, "type": "recruitee", "company": company, "url": f"https://{slug}.recruitee.com/api/offers/", "discovered": True}
    if provider == "greenhouse":
        return {
            "id": bid,
            "type": "greenhouse",
            "company": company,
            "url": f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs?content=true",
            "detailBaseUrl": f"https://boards-api.greenhouse.io/v1/boards/{slug}/jobs/",
            "discovered": True,
        }
    if provider == "lever":
        return {
            "id": bid,
            "type": "lever",
            "company": company,
            "url": f"https://api.lever.co/v0/postings/{slug}?mode=json",
            "discovered": True,
        }
    return {
        "id": bid,
        "type": "ashby",
        "company": company,
        "url": f"https://api.ashbyhq.com/posting-api/job-board/{slug}",
        "discovered": True,
    }


def discover_ats_boards_via_cdx(
    conn: Any | None,
    settings: dict[str, Any],
    limiter: AtsLimiter,
    *,
    existing_board_urls: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Discover new ATS boards via Common Crawl CDX with SQLite cache + rotating cursor."""
    cfg = settings.get("atsDiscovery") or {}
    if not isinstance(cfg, dict) or not cfg.get("enabled", False):
        return [], {"enabled": False, "selected": 0}

    cache_hours = float(cfg.get("cacheHours", 24.0))
    max_per_cycle = int(cfg.get("maxBoardsPerCycle", 25))
    cdx_limit = int(cfg.get("cdxLimitPerPattern", 120))
    providers = [
        str(p).lower()
        for p in (cfg.get("providers") or ["personio", "workable", "recruitee", "greenhouse", "lever", "ashby"])
    ]
    seed_slugs = cfg.get("seedSlugs") or {}

    cached_boards: list[dict[str, Any]] = []
    cursor = 0
    cache_fresh = False

    if conn is not None:
        state = get_source_state(conn, _CDX_DISCOVERY_STATE_ID)
        if state and isinstance(state.get("payload"), dict):
            payload = state["payload"]
            cached_boards = [b for b in (payload.get("boards") or []) if isinstance(b, dict)]
            cursor = int(payload.get("cursor") or 0)
            disc_at = state.get("discovered_at")
            if disc_at and cached_boards:
                try:
                    dt = datetime.fromisoformat(str(disc_at).replace("Z", "+00:00"))
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    age_h = (datetime.now(timezone.utc) - dt).total_seconds() / 3600.0
                    cache_fresh = age_h < cache_hours
                except ValueError:
                    cache_fresh = False

    provider_counts: dict[str, int] = {}
    cdx_errors: list[str] = []

    if not cache_fresh:
        index_api = str(cfg.get("cdxApiUrl") or "")
        if not index_api:
            index_api = _CDX_FALLBACK_INDEX_API
            try:
                coll_resp = limiter.get(str(cfg.get("collinfoUrl") or _CDX_DEFAULT_COLLINFO_URL))
                if coll_resp.status_code == 200:
                    colls = json.loads(coll_resp.text)
                    if isinstance(colls, list) and colls and isinstance(colls[0], dict):
                        if colls[0].get("cdx-api"):
                            index_api = str(colls[0]["cdx-api"])
            except Exception as exc:
                cdx_errors.append(f"collinfo:{type(exc).__name__}")

        cdx_queries: dict[str, str] = {
            "personio": f"{index_api}?url=jobs.personio.de&matchType=domain&output=json&limit={cdx_limit}&filter=status:200",
            "workable": f"{index_api}?url=apply.workable.com&matchType=domain&output=json&limit={cdx_limit}&filter=status:200",
            "recruitee": f"{index_api}?url=recruitee.com&matchType=domain&output=json&limit={cdx_limit}&filter=status:200&filter=!urlkey:^com,recruitee\\)/",
            "greenhouse": f"{index_api}?url=boards.greenhouse.io/*&output=json&limit={cdx_limit}&filter=status:200",
            "lever": f"{index_api}?url=jobs.lever.co/*&output=json&limit={cdx_limit}&filter=status:200",
            "ashby": f"{index_api}?url=jobs.ashbyhq.com/*&output=json&limit={cdx_limit}&filter=status:200",
        }

        discovered_map: dict[tuple[str, str], dict[str, Any]] = {}
        for provider in providers:
            slugs_found: set[str] = set()
            for raw_slug in (seed_slugs.get(provider) or [] if isinstance(seed_slugs, dict) else []):
                clean_s = str(raw_slug).strip().lower()
                if _SLUG_RE.match(clean_s) and clean_s not in _RESERVED_ATS_SLUGS:
                    slugs_found.add(clean_s)

            qurl = cdx_queries.get(provider)
            if qurl:
                try:
                    cresp = limiter.get(qurl, max_bytes=_ATS_API_FEED_MAX_BYTES)
                    if cresp.status_code == 200:
                        for line in cresp.text.splitlines():
                            line = line.strip()
                            if not line:
                                continue
                            try:
                                row = json.loads(line)
                            except json.JSONDecodeError:
                                continue
                            slug = _extract_cdx_slug(provider, str(row.get("url") or ""))
                            if slug:
                                slugs_found.add(slug)
                except Exception as exc:
                    cdx_errors.append(f"{provider}:{type(exc).__name__}")

            provider_counts[provider] = len(slugs_found)
            for slug in sorted(slugs_found):
                discovered_map[(provider, slug)] = _build_discovered_board(provider, slug)

        # Preserve previously cached boards if CDX had transient errors so discovery stays resilient
        if discovered_map:
            cached_boards = list(discovered_map.values())
            cursor = 0

    known_urls = {canonical_apply_url_key(u) for u in (existing_board_urls or set()) if u}
    eligible = [
        b
        for b in cached_boards
        if canonical_apply_url_key(str(b.get("url") or "")) not in known_urls
    ]
    if not eligible:
        selected: list[dict[str, Any]] = []
        new_cursor = 0
    else:
        start = cursor % len(eligible)
        selected = [eligible[(start + idx) % len(eligible)] for idx in range(min(max_per_cycle, len(eligible)))]
        new_cursor = (start + len(selected)) % len(eligible)

    if conn is not None:
        save_source_discovery_cache(
            conn,
            _CDX_DISCOVERY_STATE_ID,
            {"boards": cached_boards, "cursor": new_cursor, "provider_counts": provider_counts},
        )

    return selected, {
        "enabled": True,
        "cache_hit": cache_fresh,
        "total_discovered": len(eligible),
        "selected": len(selected),
        "provider_counts": provider_counts,
        "errors": cdx_errors,
    }


_BOARD_ADAPTERS: Final[dict[str, Any]] = {
    "greenhouse": _fetch_greenhouse_board,
    "lever": _fetch_lever_board,
    "ashby": _fetch_ashby_board,
    "smartrecruiters": _fetch_smartrecruiters_board,
    "jsonld": _fetch_jsonld_board,
    "personio": _fetch_personio_board,
    "workable": _fetch_workable_board,
    "recruitee": _fetch_recruitee_board,
    "workingstudentjobs": _fetch_workingstudentjobs_board,
    "germantechjobs": _fetch_germantechjobs_board,
    "4dayweek": _fetch_4dayweek_board,
    "backinjob": _fetch_backinjob_board,
    "arbeitnow": _fetch_arbeitnow_board,
    "himalayas": _fetch_himalayas_board,
    "jobicy": _fetch_jobicy_board,
    "remoteok": _fetch_remoteok_board,
    "weworkremotely": _fetch_weworkremotely_board,
    "workingnomads": _fetch_workingnomads_board,
    "remotive": _fetch_remotive_board,
    "bund": _fetch_bund_board,
    "rss": _fetch_backinjob_board,
}


def compute_filter_fingerprint(settings: dict[str, Any]) -> str:
    """Stable hash of Stage 0 filter rules, decisionGate sanity mode, and code version."""
    blob = json.dumps(settings.get("filters", {}), sort_keys=True, ensure_ascii=False)
    if "decisionGate" in settings:
        dg_enabled = bool((settings.get("decisionGate") or {}).get("enabled", False))
        payload = f"{FILTER_VERSION}:dg={int(dg_enabled)}:{blob}"
    else:
        payload = f"{FILTER_VERSION}:{blob}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _reconcile_stage0_filter_changes(
    conn: Any,
    filter_fp: str,
    *,
    now_iso: str,
    sanity_only: bool = False,
    settings: dict[str, Any] | None = None,
) -> dict[str, int]:
    """Reconcile Stage 0 eligibility rows when filter version or decisionGate sanity mode changes."""
    state_row = get_source_state(conn, "stage0:filter_version")
    prev_fp = str((state_row or {}).get("discovered_at") or "").strip()
    stats = {"reconciled": 0, "newly_excluded": 0, "restored": 0}
    if prev_fp == filter_fp:
        return stats

    open_rows = conn.execute(
        """
        SELECT j.id, j.company, j.title, j.description, j.skills, j.first_seen_at,
               e.fingerprint AS elig_fp, e.quote AS elig_quote
        FROM jobs j
        LEFT JOIN eligibility e ON e.job_id = j.id
        LEFT JOIN outputs o ON o.job_id = j.id AND o.kind = 'letter'
        WHERE j.closed_at IS NULL
          AND COALESCE(o.status, '') NOT IN ('approved', 'rejected', 'pending_approval', 'auto_ready')
        ORDER BY j.id ASC
        """
    ).fetchall()

    with conn:
        for r in open_rows:
            jid = int(r["id"])
            pf = evaluate_hard_filters(
                {
                    "company": r["company"],
                    "title": r["title"],
                    "description": r["description"],
                    "skills": r["skills"],
                },
                settings=settings,
            )
            stats["reconciled"] += 1
            elig_fp = str(r["elig_fp"] or "")
            elig_quote = str(r["elig_quote"] or "")

            if sanity_only:
                if elig_fp.startswith("stage0:") and elig_quote != "expired_or_closed":
                    conn.execute(
                        "DELETE FROM eligibility WHERE job_id = ? AND fingerprint LIKE 'stage0:%'",
                        (jid,),
                    )
                    conn.execute(
                        """
                        INSERT INTO rank_state (
                            job_id, rank_fingerprint, score, tier, chunk_count,
                            ranked_at, first_seen_at, rank_attempts
                        ) VALUES (?, '', ?, ?, 1, NULL, ?, 0)
                        ON CONFLICT(job_id) DO NOTHING
                        """,
                        (
                            jid,
                            float(pf.priority_tier),
                            f"P{pf.priority_tier}",
                            str(r["first_seen_at"] or now_iso),
                        ),
                    )
                    stats["restored"] += 1
                continue

            if not pf.passed:
                quote = pf.disqualifier_quote or "stage0_excluded"
                pf_meta = {
                    "stage0_verdict": pf.verdict,
                    "priority_tier": pf.priority_tier,
                    "employment_kind": pf.employment_kind,
                    "location_mode": pf.location_mode,
                    "exclusion_reasons": list(pf.exclusion_reasons),
                }
                conn.execute(
                    """
                    INSERT INTO eligibility (
                        job_id, verdict, quote, quote_hash, requirements_json,
                        fingerprint, chunk_count, rank_attempts, updated_at
                    ) VALUES (?, 'INELIGIBLE', ?, ?, ?, ?, 1, 0, ?)
                    ON CONFLICT(job_id) DO UPDATE SET
                        verdict = 'INELIGIBLE',
                        quote = excluded.quote,
                        quote_hash = excluded.quote_hash,
                        requirements_json = excluded.requirements_json,
                        fingerprint = excluded.fingerprint,
                        updated_at = excluded.updated_at
                    """,
                    (
                        jid,
                        quote,
                        normalized_hash(quote),
                        json.dumps(pf_meta, ensure_ascii=False),
                        f"stage0:{filter_fp}",
                        now_iso,
                    ),
                )
                stats["newly_excluded"] += 1
            elif elig_fp.startswith("stage0:") and elig_fp != f"stage0:{filter_fp}":
                conn.execute(
                    "DELETE FROM eligibility WHERE job_id = ? AND fingerprint LIKE 'stage0:%'",
                    (jid,),
                )
                conn.execute(
                    """
                    INSERT INTO rank_state (
                        job_id, rank_fingerprint, score, tier, chunk_count,
                        ranked_at, first_seen_at, rank_attempts
                    ) VALUES (?, '', ?, ?, 1, NULL, ?, 0)
                    ON CONFLICT(job_id) DO NOTHING
                    """,
                    (
                        jid,
                        float(pf.priority_tier),
                        f"P{pf.priority_tier}",
                        str(r["first_seen_at"] or now_iso),
                    ),
                )
                stats["restored"] += 1

    save_source_discovery_cache(
        conn,
        "stage0:filter_version",
        {"filter_fingerprint": filter_fp, **stats},
        discovered_at=filter_fp,
    )
    return stats


def ingest_job_records(
    conn: Any,
    records: list[dict[str, Any]],
    *,
    filter_fingerprint: str = "stage0",
    now_iso: str | None = None,
    max_age_days: int = DEFAULT_FRESHNESS_DAYS,
    tz_name: str = DEFAULT_TIMEZONE,
    enforce_freshness: bool = True,
    sanity_only: bool = False,
    settings: dict[str, Any] | None = None,
) -> dict[str, int]:
    """Upsert jobs & job_listings with cross-source title_key dedup, 30d window, and Stage 0 filters."""
    ts = now_iso or utc_now_iso()
    cutoff_day = rolling_cutoff_day(ts, max_age_days=max_age_days, tz_name=tz_name)
    stats = {
        "processed": 0,
        "inserted_or_updated": 0,
        "dedup_merged": 0,
        "stale_posted_rejected": 0,
        "expired_or_closed": 0,
        "prefilter_passed": 0,
        "prefilter_excluded": 0,
    }

    with conn:
        for rec in records:
            apply_url = normalize_text(str(rec.get("apply_url", "")))
            title = normalize_text(str(rec.get("title", "")))
            company = normalize_text(str(rec.get("company", "")))
            if not apply_url or not title:
                continue

            stats["processed"] += 1
            posted_norm, posted_day = normalize_posted_at(rec.get("posted_at"), tz_name=tz_name)
            if enforce_freshness and posted_day and posted_day < cutoff_day:
                stats["stale_posted_rejected"] += 1
                continue

            url_key = canonical_apply_url_key(apply_url)
            title_key = canonical_title_key(company, title)
            desc = normalize_text(str(rec.get("description", "")))
            skills = normalize_text(str(rec.get("skills", "")))
            loc = normalize_text(str(rec.get("location", "")))
            emp_type = normalize_text(str(rec.get("employment_type", "")))
            valid_through = rec.get("valid_through")
            liveness_status = rec.get("liveness_status")

            is_closed = bool(
                (isinstance(liveness_status, int) and liveness_status in (404, 410))
                or rec.get("heading_closed_phrase")
                or rec.get("expired_via_valid_through")
                or is_valid_through_expired(valid_through)
            )
            closed_at = ts if is_closed else None
            if is_closed:
                stats["expired_or_closed"] += 1

            # Store full enriched description preserving location/employment header cleanly for downstream stages
            full_desc = normalize_text(
                "\n".join(
                    p
                    for p in (
                        f"Location: {loc}" if loc else "",
                        f"Employment: {emp_type}" if emp_type else "",
                        desc,
                    )
                    if p
                )
            )
            incoming_origin = str(rec.get("origin") or "ats")

            existing = conn.execute(
                """
                SELECT id, first_seen_at, apply_url, origin, description, skills,
                       posted_at, posted_day
                FROM jobs
                WHERE apply_url_key = ?
                """,
                (url_key,),
            ).fetchone()
            matched_by_title = False
            if existing is None and title_key:
                existing = conn.execute(
                    """
                    SELECT id, first_seen_at, apply_url, origin, description, skills,
                           posted_at, posted_day
                    FROM jobs
                    WHERE title_key = ?
                    """,
                    (title_key,),
                ).fetchone()
                matched_by_title = existing is not None

            if existing is None:
                cur = conn.execute(
                    """
                    INSERT INTO jobs (
                        apply_url_key, apply_url, title_key, company, title,
                        description, skills, posted_at, posted_day, first_seen_at, closed_at,
                        origin, liveness_status, liveness_checked_at, valid_through
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        url_key,
                        apply_url,
                        title_key,
                        company,
                        title,
                        full_desc,
                        skills,
                        posted_norm,
                        posted_day,
                        ts,
                        closed_at,
                        incoming_origin,
                        liveness_status,
                        ts if liveness_status is not None else None,
                        valid_through,
                    ),
                )
                job_id = int(cur.lastrowid)
                first_seen = ts
                eval_rec = rec
            else:
                job_id = int(existing["id"])
                first_seen = str(existing["first_seen_at"])
                existing_desc = str(existing["description"] or "")
                existing_origin = str(existing["origin"] or "")
                if matched_by_title:
                    stats["dedup_merged"] += 1

                # Preserve richer descriptions & direct-ATS apply links when merging cross-source copies
                prefer_incoming_url = (
                    (not matched_by_title)
                    or (incoming_origin in _DIRECT_ATS_ORIGINS and existing_origin not in _DIRECT_ATS_ORIGINS)
                )
                merged_apply_url = apply_url if prefer_incoming_url else str(existing["apply_url"])
                merged_origin = incoming_origin if prefer_incoming_url else existing_origin
                merged_desc = full_desc if len(full_desc) >= len(existing_desc) else existing_desc
                merged_skills = skills if len(skills) >= len(str(existing["skills"] or "")) else str(existing["skills"] or "")

                conn.execute(
                    """
                    UPDATE jobs SET
                        apply_url = ?, title_key = ?, company = ?, title = ?,
                        description = ?, skills = ?,
                        posted_at = COALESCE(?, posted_at),
                        posted_day = COALESCE(?, posted_day),
                        closed_at = ?, origin = ?,
                        liveness_status = COALESCE(?, liveness_status),
                        liveness_checked_at = COALESCE(?, liveness_checked_at),
                        valid_through = COALESCE(?, valid_through)
                    WHERE id = ?
                    """,
                    (
                        merged_apply_url,
                        title_key,
                        company,
                        title,
                        merged_desc,
                        merged_skills,
                        posted_norm,
                        posted_day,
                        closed_at,
                        merged_origin,
                        liveness_status,
                        ts if liveness_status is not None else None,
                        valid_through,
                        job_id,
                    ),
                )
                eval_rec = {**rec, "description": merged_desc, "skills": merged_skills}

            stats["inserted_or_updated"] += 1

            conn.execute(
                """
                INSERT INTO job_listings (
                    job_id, source_id, external_id, listing_url, first_seen_at, last_seen_at, closed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(source_id, external_id) DO UPDATE SET
                    job_id = excluded.job_id,
                    listing_url = excluded.listing_url,
                    last_seen_at = excluded.last_seen_at,
                    closed_at = excluded.closed_at
                """,
                (
                    job_id,
                    str(rec.get("source_id") or "manual"),
                    str(rec.get("external_id") or url_key),
                    str(rec.get("listing_url") or apply_url),
                    first_seen,
                    ts,
                    closed_at,
                ),
            )

            pf = evaluate_hard_filters(eval_rec, settings=settings)
            pf_meta = {
                "stage0_verdict": "SANITY_PASS" if (sanity_only and not is_closed) else pf.verdict,
                "priority_tier": pf.priority_tier,
                "employment_kind": pf.employment_kind,
                "location_mode": pf.location_mode,
                "exclusion_reasons": [] if sanity_only else list(pf.exclusion_reasons),
            }

            stage0_reject = is_closed if sanity_only else (is_closed or not pf.passed)
            if stage0_reject:
                stats["prefilter_excluded"] += 1
                quote = "expired_or_closed" if is_closed else (pf.disqualifier_quote or "stage0_excluded")
                conn.execute(
                    """
                    INSERT INTO eligibility (
                        job_id, verdict, quote, quote_hash, requirements_json,
                        fingerprint, chunk_count, rank_attempts, updated_at
                    ) VALUES (?, 'INELIGIBLE', ?, ?, ?, ?, 1, 0, ?)
                    ON CONFLICT(job_id) DO UPDATE SET
                        verdict = 'INELIGIBLE',
                        quote = excluded.quote,
                        quote_hash = excluded.quote_hash,
                        requirements_json = excluded.requirements_json,
                        fingerprint = excluded.fingerprint,
                        updated_at = excluded.updated_at
                    """,
                    (
                        job_id,
                        quote,
                        normalized_hash(quote),
                        json.dumps(pf_meta, ensure_ascii=False),
                        f"stage0:{filter_fingerprint}",
                        ts,
                    ),
                )
            else:
                stats["prefilter_passed"] += 1
                # If a job previously failed Stage 0 (e.g. before board content fetch or edit)
                # and now passes Stage 0, clear only its stale stage0 auto-exclusion row.
                conn.execute(
                    "DELETE FROM eligibility WHERE job_id = ? AND fingerprint LIKE 'stage0:%'",
                    (job_id,),
                )
                conn.execute(
                    """
                    INSERT INTO rank_state (
                        job_id, rank_fingerprint, score, tier, chunk_count,
                        ranked_at, first_seen_at, rank_attempts
                    ) VALUES (?, ?, ?, ?, 1, NULL, ?, 0)
                    ON CONFLICT(job_id) DO NOTHING
                    """,
                    (
                        job_id,
                        "",
                        float(pf.priority_tier),
                        f"P{pf.priority_tier}",
                        first_seen,
                    ),
                )

    return stats


def run_preflight(settings: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Verify blocked-host/path policy and live HTTP 200 reachability across enabled boards."""
    blocked_hosts = list(settings.get("blockedHosts", ["linkedin.com", "indeed.com"]))
    boards = [b for b in settings.get("boards", []) if b.get("enabled", True)]

    blocked_checks: list[dict[str, Any]] = []
    board_checks: list[dict[str, Any]] = []
    all_ok = True

    with AtsLimiter(blocked_hosts=blocked_hosts) as limiter:
        for host in blocked_hosts:
            probe_url = f"https://www.{host}/jobs"
            skipped = False
            try:
                limiter.get(probe_url)
            except BlockedHostError:
                skipped = True
            blocked_checks.append({"host": host, "probe_url": probe_url, "skipped_no_request": skipped})
            if not skipped:
                all_ok = False

        bund_probe = "https://www.service.bund.de/Content/DE/Stellen/Suche/Formular.html"
        bund_skipped = False
        try:
            limiter.get(bund_probe)
        except BlockedHostError:
            bund_skipped = True
        blocked_checks.append(
            {"host": "service.bund.de/Suche", "probe_url": bund_probe, "skipped_no_request": bund_skipped}
        )
        if not bund_skipped:
            all_ok = False

        for board in boards:
            urls = [str(u) for u in (board.get("urls") or [board.get("url", "")]) if u]
            url = urls[0] if urls else ""
            bid = str(board.get("id", url))
            btype = str(board.get("type", "jsonld")).lower()
            t0 = time.monotonic()
            try:
                limiter.assert_allowed_url(url)
                resp = limiter.get(url, max_bytes=_board_max_bytes(board))
                elapsed_ms = int((time.monotonic() - t0) * 1000)
                item_count = None
                if resp.status_code == 200 and btype in (
                    "greenhouse",
                    "lever",
                    "ashby",
                    "smartrecruiters",
                    "workingstudentjobs",
                    "germantechjobs",
                    "4dayweek",
                    "arbeitnow",
                    "himalayas",
                    "jobicy",
                    "remoteok",
                    "workingnomads",
                    "remotive",
                    "workable",
                    "recruitee",
                ):
                    parsed = json.loads(resp.text)
                    if isinstance(parsed, list):
                        item_count = len(parsed)
                    elif isinstance(parsed, dict):
                        item_count = len(
                            parsed.get("jobs")
                            or parsed.get("data")
                            or parsed.get("offers")
                            or parsed.get("content")
                            or parsed.get("postings")
                            or []
                        )
                elif resp.status_code == 200 and btype in ("backinjob", "weworkremotely", "bund", "rss"):
                    item_count = len(_parse_rss_feed(resp.text))
                elif resp.status_code == 200 and btype == "personio":
                    root = lxml_etree.fromstring(resp.content, parser=_XML_SAFE_PARSER)
                    item_count = len(root.xpath(".//position")) if root is not None else 0
                elif resp.status_code == 200 and btype == "jsonld":
                    item_count = len(extract_jsonld_job_postings(resp.text, page_url=resp.url))
                ok_row = resp.status_code == 200
                if not ok_row:
                    all_ok = False
                board_checks.append(
                    {
                        "id": bid,
                        "type": btype,
                        "url": url,
                        "status_code": resp.status_code,
                        "bytes": len(resp.content),
                        "items": item_count,
                        "elapsed_ms": elapsed_ms,
                        "ok": ok_row,
                    }
                )
            except BlockedHostError as exc:
                board_checks.append(
                    {"id": bid, "type": btype, "url": url, "status": "skipped_blocked_host", "detail": str(exc)}
                )
            except Exception as exc:
                all_ok = False
                board_checks.append(
                    {
                        "id": bid,
                        "type": btype,
                        "url": url,
                        "ok": False,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )

    report = {
        "ok": all_ok,
        "checked_at": utc_now_iso(),
        "blocked_hosts_verified": blocked_checks,
        "boards_checked": len(board_checks),
        "boards_ok": sum(1 for b in board_checks if b.get("ok")),
        "boards": board_checks,
    }
    return all_ok, report


_STAGE0_CYCLE_STATE_ID: Final[str] = "stage0_cycle_state"
_STAGE0_CDX_INFLIGHT_STATE_ID: Final[str] = "stage0_cdx_inflight"


def _empty_ingest_stats() -> dict[str, int]:
    """Return zero-initialized aggregate stats matching ingest_job_records output."""
    return {
        "processed": 0,
        "inserted_or_updated": 0,
        "dedup_merged": 0,
        "stale_posted_rejected": 0,
        "expired_or_closed": 0,
        "prefilter_passed": 0,
        "prefilter_excluded": 0,
    }


def _merge_ingest_stats(total: dict[str, int], delta: dict[str, int]) -> None:
    """Accumulate per-board ingest_job_records counts into total in place."""
    for key in total:
        total[key] += int(delta.get(key, 0))


def _resolve_cycle_discovery_boards(
    conn: Any,
    settings: dict[str, Any],
    limiter: AtsLimiter,
    *,
    existing_urls: set[str],
    effective_cooldown: float,
    now_iso: str | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Reuse an interrupted cycle's CDX slice within cooldown, or discover next CDX batch."""
    if effective_cooldown > 0:
        inflight = get_source_state(conn, _STAGE0_CDX_INFLIGHT_STATE_ID)
        if (
            inflight is not None
            and is_board_within_cooldown(
                inflight.get("discovered_at"),
                now_iso=now_iso,
                cooldown_minutes=effective_cooldown,
            )
            and isinstance(inflight.get("payload"), dict)
        ):
            saved_boards = [
                b for b in (inflight["payload"].get("boards") or []) if isinstance(b, dict)
            ]
            if saved_boards:
                return saved_boards, {
                    "enabled": True,
                    "cache_hit": True,
                    "resumed_inflight": True,
                    "selected": len(saved_boards),
                }

    disc_boards, discovery_meta = discover_ats_boards_via_cdx(
        conn,
        settings,
        limiter,
        existing_board_urls=existing_urls,
    )
    if effective_cooldown > 0 and disc_boards:
        save_source_discovery_cache(
            conn,
            _STAGE0_CDX_INFLIGHT_STATE_ID,
            {"boards": disc_boards},
            discovered_at=now_iso or utc_now_iso(),
        )
    return disc_boards, discovery_meta


def run_ingest_cycle(
    *,
    db_path: Path = DEFAULT_DB_PATH,
    backup_path: Path | None = DEFAULT_BACKUP_PATH,
    settings_path: Path = DEFAULT_SETTINGS_PATH,
    max_details_per_board: int = 10,
    board_filter: set[str] | None = None,
    transport: Any | None = None,
    limiter_kwargs: dict[str, Any] | None = None,
    now_iso: str | None = None,
    cooldown_minutes: float = 0.0,
    force_ingest: bool = False,
) -> dict[str, Any]:
    """Execute Stage 0 ATS/aggregator ingestion, per-board checkpoints, dedup, and 30d filters."""
    settings = load_settings(settings_path)
    blocked_hosts = list(settings.get("blockedHosts", ["linkedin.com", "indeed.com"]))
    freshness_cfg = settings.get("freshness") or {}
    max_age_days = int(freshness_cfg.get("maxAgeDays", DEFAULT_FRESHNESS_DAYS))
    tz_name = str(freshness_cfg.get("timezone", DEFAULT_TIMEZONE))

    boards = [b for b in settings.get("boards", []) if b.get("enabled", True)]
    if board_filter:
        boards = [b for b in boards if b.get("id") in board_filter]

    filter_fp = compute_filter_fingerprint(settings)
    sanity_only = bool((settings.get("decisionGate") or {}).get("enabled", False))
    started_at = now_iso or utc_now_iso()
    cutoff_day = rolling_cutoff_day(started_at, max_age_days=max_age_days, tz_name=tz_name)
    effective_cooldown = 0.0 if force_ingest else max(0.0, float(cooldown_minutes or 0.0))

    conn = connect(db_path=db_path)
    run_id = None
    try:
        init_schema(conn)
        if boards:
            _reconcile_stage0_filter_changes(
                conn, filter_fp, now_iso=started_at, sanity_only=sanity_only, settings=settings
            )
        with conn:
            cur = conn.execute(
                "INSERT INTO runs (started_at, mode) VALUES (?, ?)",
                (started_at, "stage0_ingest"),
            )
            run_id = int(cur.lastrowid)

        ingest_stats = _empty_ingest_stats()
        board_summaries: list[dict[str, Any]] = []
        discovery_meta: dict[str, Any] = {"enabled": False, "selected": 0}
        boards_executed = 0
        boards_skipped_cooldown = 0

        if effective_cooldown > 0 and board_filter is None:
            cycle_state = get_source_state(conn, _STAGE0_CYCLE_STATE_ID)
            if cycle_state is not None and is_board_within_cooldown(
                cycle_state.get("discovered_at"),
                now_iso=now_iso,
                cooldown_minutes=effective_cooldown,
            ):
                for board in boards:
                    bid = str(board.get("id"))
                    btype = str(board.get("type", "jsonld")).lower()
                    board_summaries.append(
                        {
                            "id": bid,
                            "type": btype,
                            "skipped_cooldown": True,
                            "last_ingested_at": cycle_state.get("discovered_at"),
                        }
                    )
                    boards_skipped_cooldown += 1
                discovery_meta = {
                    "enabled": bool((settings.get("atsDiscovery") or {}).get("enabled", False)),
                    "skipped_cooldown": True,
                    "selected": 0,
                }
                backup_target = Path(backup_path) if backup_path is not None else None
                if backup_target is not None and not backup_target.exists():
                    written_backup = backup_ledger(conn, backup_path=backup_target)
                else:
                    written_backup = backup_target
                summary = {
                    "started_at": started_at,
                    "ended_at": utc_now_iso(),
                    "cutoff_day": cutoff_day,
                    "filter_fingerprint": filter_fp,
                    "discovery": discovery_meta,
                    "boards": board_summaries,
                    "boards_executed": 0,
                    "boards_skipped_cooldown": boards_skipped_cooldown,
                    "stats": ingest_stats,
                    "backup_path": str(written_backup) if written_backup is not None else None,
                }
                with conn:
                    conn.execute(
                        "UPDATE runs SET ended_at = ?, result = ? WHERE id = ?",
                        (summary["ended_at"], json.dumps(summary["stats"]), run_id),
                    )
                return summary

        last_ingested_map = get_board_last_ingested_map(conn) if effective_cooldown > 0 else {}
        known_index = KnownJobIndex(conn)
        ctx = IngestContext(
            conn=conn,
            known_index=known_index,
            cutoff_day=cutoff_day,
            tz_name=tz_name,
            max_age_days=max_age_days,
            settings=settings,
        )

        lim_args: dict[str, Any] = {"blocked_hosts": blocked_hosts, "transport": transport}
        if limiter_kwargs:
            lim_args.update(limiter_kwargs)

        had_transient_board_error = False
        with AtsLimiter(**lim_args) as limiter:
            if board_filter is None:
                existing_urls = {
                    str(u)
                    for b in boards
                    for u in (b.get("urls") or [b.get("url", "")])
                    if u
                }
                disc_boards, discovery_meta = _resolve_cycle_discovery_boards(
                    conn,
                    settings,
                    limiter,
                    existing_urls=existing_urls,
                    effective_cooldown=effective_cooldown,
                    now_iso=now_iso,
                )
                boards.extend(disc_boards)

            for board in boards:
                bid = str(board.get("id"))
                btype = str(board.get("type", "jsonld")).lower()
                if effective_cooldown > 0 and is_board_within_cooldown(
                    last_ingested_map.get(bid),
                    now_iso=now_iso,
                    cooldown_minutes=effective_cooldown,
                ):
                    boards_skipped_cooldown += 1
                    board_summaries.append(
                        {
                            "id": bid,
                            "type": btype,
                            "skipped_cooldown": True,
                            "last_ingested_at": last_ingested_map.get(bid),
                        }
                    )
                    continue

                adapter = _BOARD_ADAPTERS.get(btype)
                if adapter is None:
                    board_summaries.append({"id": bid, "error": f"Unknown board type {btype!r}"})
                    had_transient_board_error = True
                    continue
                try:
                    for u in (board.get("urls") or [board.get("url", "")]):
                        if u:
                            limiter.assert_allowed_url(str(u))
                    recs, meta = adapter(board, limiter, max_details_per_board, ctx)
                    for rec in recs:
                        known_index.remember(rec)
                    board_ts = now_iso or utc_now_iso()
                    board_stats = ingest_job_records(
                        conn,
                        recs,
                        filter_fingerprint=filter_fp,
                        now_iso=board_ts,
                        max_age_days=max_age_days,
                        tz_name=tz_name,
                        enforce_freshness=True,
                        sanity_only=sanity_only,
                        settings=settings,
                    )
                    _merge_ingest_stats(ingest_stats, board_stats)
                    mark_board_ingested(
                        conn,
                        bid,
                        ingested_at=board_ts,
                        meta={"extracted": len(recs), **board_stats},
                    )
                    boards_executed += 1
                    board_summaries.append({"id": bid, "type": btype, "extracted": len(recs), **meta})
                except BlockedHostError as exc:
                    board_summaries.append({"id": bid, "type": btype, "skipped_blocked_host": str(exc)})
                except Exception as exc:
                    had_transient_board_error = True
                    board_summaries.append({"id": bid, "type": btype, "error": f"{type(exc).__name__}: {exc}"})

        if board_filter is None and not had_transient_board_error:
            cycle_ts = now_iso or utc_now_iso()
            save_source_discovery_cache(
                conn,
                _STAGE0_CYCLE_STATE_ID,
                {
                    "boards_executed": boards_executed,
                    "boards_skipped_cooldown": boards_skipped_cooldown,
                    "had_transient_board_error": had_transient_board_error,
                    **ingest_stats,
                },
                discovered_at=cycle_ts,
            )
            # Clear in-flight CDX slice once the cycle completes so the next cycle advances cursor.
            save_source_discovery_cache(
                conn,
                _STAGE0_CDX_INFLIGHT_STATE_ID,
                {"boards": []},
                discovered_at=cycle_ts,
            )

        written_backup = backup_ledger(conn, backup_path=backup_path) if backup_path is not None else None
        summary = {
            "started_at": started_at,
            "ended_at": utc_now_iso(),
            "cutoff_day": cutoff_day,
            "filter_fingerprint": filter_fp,
            "discovery": discovery_meta,
            "boards": board_summaries,
            "boards_executed": boards_executed,
            "boards_skipped_cooldown": boards_skipped_cooldown,
            "stats": ingest_stats,
            "backup_path": str(written_backup) if written_backup is not None else None,
        }
        with conn:
            conn.execute(
                "UPDATE runs SET ended_at = ?, result = ? WHERE id = ?",
                (summary["ended_at"], json.dumps(summary["stats"]), run_id),
            )
        return summary
    except Exception as exc:
        if run_id is not None:
            with conn:
                conn.execute(
                    "UPDATE runs SET ended_at = ?, error = ? WHERE id = ?",
                    (utc_now_iso(), f"{type(exc).__name__}: {exc}", run_id),
                )
        raise
    finally:
        conn.close()


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for ingest_jobs."""
    parser = argparse.ArgumentParser(
        description="ŽYREN JobPilot Stage 0 ingestion, liveness check, and ledger initialization."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--init-db",
        action="store_true",
        help="Initialize the SQLite ledger schema and write an initial backup.",
    )
    mode.add_argument(
        "--preflight",
        action="store_true",
        help="Validate configured ATS boards, HTTP reachability, and blocked-host guard.",
    )
    mode.add_argument(
        "--run",
        action="store_true",
        help="Run Stage 0 job ingestion, pre-filtering, and ledger backup.",
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=DEFAULT_DB_PATH,
        help=f"Override SQLite ledger path (default: {DEFAULT_DB_PATH}).",
    )
    parser.add_argument(
        "--backup-path",
        type=Path,
        default=DEFAULT_BACKUP_PATH,
        help=f"Override SQLite backup path (default: {DEFAULT_BACKUP_PATH}).",
    )
    parser.add_argument(
        "--settings-path",
        type=Path,
        default=DEFAULT_SETTINGS_PATH,
        help=f"Override settings.json path (default: {DEFAULT_SETTINGS_PATH}).",
    )
    parser.add_argument(
        "--max-details",
        type=int,
        default=10,
        help="Maximum per-job detail requests per board during --run (default: 10).",
    )
    parser.add_argument(
        "--board",
        action="append",
        default=None,
        help="Optional board id filter for --run (repeatable).",
    )
    parser.add_argument(
        "--cooldown-minutes",
        type=float,
        default=0.0,
        help="Skip boards already ingested within this many minutes (default: 0, disabled).",
    )
    parser.add_argument(
        "--force-ingest",
        action="store_true",
        help="Bypass Stage 0 per-board cooldown checkpoints and re-scrape enabled boards.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ledger initialization and Stage 0 ingestion."""
    args = build_parser().parse_args(argv)

    if args.init_db:
        summary = init_ledger(db_path=args.db_path, backup_path=args.backup_path)
        print(json.dumps(summary, indent=2))
        return 0

    if args.preflight:
        settings = load_settings(args.settings_path)
        ok, report = run_preflight(settings)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if ok else 1

    if args.run:
        summary = run_ingest_cycle(
            db_path=args.db_path,
            backup_path=args.backup_path,
            settings_path=args.settings_path,
            max_details_per_board=args.max_details,
            board_filter=set(args.board) if args.board else None,
            cooldown_minutes=args.cooldown_minutes,
            force_ingest=args.force_ingest,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
