"""
Job Fetcher Utility
Fetches active job postings for recommended roles from the curated local dataset.

Matching is score-based rather than first-match-wins: a role title is tokenised
and every opening is ranked by IDF-weighted token overlap, with the job title
weighted far above the skills list, plus a phrase-containment bonus and a light
seniority nudge.

The IDF weighting is what stops generic title words from dominating. Tokens like
"engineer", "analyst", and "executive" occur in many openings, so they earn
little; distinctive tokens like "finance", "design", or "operations" earn a lot.
Without it, "Finance Analyst" ranked a data-analyst opening first purely because
both titles contain "analyst".
"""

import html
import json
import math
import os
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional, Tuple
from urllib.error import URLError
from urllib.parse import quote_plus
from urllib.request import Request, urlopen

import pandas as pd

# Resolved path for sample_jobs.csv
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "sample_jobs.csv")

# Columns the scoring logic depends on.
REQUIRED_COLUMNS = ("job_title", "skills_required")

_TOKEN_RE = re.compile(r"[^a-z0-9+#.]+")

# Words that carry no role identity on their own.
_STOPWORDS = {"and", "the", "for", "with", "our", "core", "team"}

# Seniority vocabulary in a role title -> experience_level label in the dataset.
_SENIORITY_HINTS = {
    "junior": "Entry-Level",
    "associate": "Entry-Level",
    "trainee": "Entry-Level",
    "graduate": "Entry-Level",
    "senior": "Senior",
    "lead": "Senior",
    "principal": "Senior",
    "head": "Senior",
}

# Relative weight of a token found in skills_required vs. in the job title.
_SKILLS_WEIGHT = 0.30
# Bonus (in units of the corpus max IDF) when the whole role name is in the title.
_PHRASE_BONUS = 2.5
# Bonus (same units) when the opening's seniority matches the role's.
_SENIORITY_BONUS = 0.25

# Cached IDF table, invalidated when the dataset size changes.
_idf_cache: Optional[Tuple[int, Dict[str, float]]] = None

# Country -> Indeed domain. Indeed runs a per-country site, and the generic
# "www.indeed.com" mostly surfaces US postings, which is useless for a
# candidate searching in India or the UAE.
INDEED_DOMAINS: Dict[str, str] = {
    "India": "in.indeed.com",
    "United States": "www.indeed.com",
    "United Kingdom": "uk.indeed.com",
    "Canada": "ca.indeed.com",
    "Australia": "au.indeed.com",
    "New Zealand": "nz.indeed.com",
    "United Arab Emirates": "ae.indeed.com",
    "Saudi Arabia": "sa.indeed.com",
    "Qatar": "qa.indeed.com",
    "Kuwait": "kw.indeed.com",
    "Bahrain": "bh.indeed.com",
    "Oman": "om.indeed.com",
    "Singapore": "sg.indeed.com",
    "Malaysia": "my.indeed.com",
    "Indonesia": "id.indeed.com",
    "Thailand": "th.indeed.com",
    "Vietnam": "vn.indeed.com",
    "Philippines": "ph.indeed.com",
    "China": "cn.indeed.com",
    "Hong Kong": "hk.indeed.com",
    "Japan": "jp.indeed.com",
    "South Korea": "kr.indeed.com",
    "Germany": "de.indeed.com",
    "France": "fr.indeed.com",
    "Netherlands": "nl.indeed.com",
    "Spain": "es.indeed.com",
    "Italy": "it.indeed.com",
    "Switzerland": "ch.indeed.com",
    "Ireland": "ie.indeed.com",
    "Poland": "pl.indeed.com",
    "Sweden": "se.indeed.com",
    "Norway": "no.indeed.com",
    "Denmark": "dk.indeed.com",
    "Finland": "fi.indeed.com",
    "Brazil": "br.indeed.com",
    "Mexico": "mx.indeed.com",
    "South Africa": "za.indeed.com",
    "Nigeria": "ng.indeed.com",
    "Kenya": "ke.indeed.com",
    "Sri Lanka": "lk.indeed.com",
    "Bangladesh": "bd.indeed.com",
    "Nepal": "np.indeed.com",
    "Pakistan": "pk.indeed.com",
}

# Country -> LinkedIn geographic ID. LinkedIn takes these in the `geoId`
# query parameter; without one the search is silently restricted to the
# visitor's own region.
LINKEDIN_GEO_IDS: Dict[str, str] = {
    "India": "102713980",
    "United States": "103644278",
    "United Kingdom": "101165590",
    "Canada": "101174742",
    "Australia": "101452733",
    "New Zealand": "101452733",
    "United Arab Emirates": "104116990",
    "Saudi Arabia": "101274290",
    "Qatar": "104022890",
    "Kuwait": "103063795",
    "Bahrain": "101464670",
    "Oman": "101063539",
    "Singapore": "102454443",
    "Malaysia": "102499462",
    "Indonesia": "102311430",
    "Thailand": "105076800",
    "Vietnam": "102056428",
    "Philippines": "102311430",
    "China": "102291662",
    "Hong Kong": "102291662",
    "Japan": "101355337",
    "South Korea": "101748736",
    "Germany": "101282230",
    "France": "105015130",
    "Netherlands": "102890719",
    "Spain": "105015130",
    "Italy": "105015130",
    "Switzerland": "101453733",
    "Ireland": "101165590",
    "Poland": "105072130",
    "Sweden": "101549249",
    "Norway": "101722218",
    "Denmark": "105115390",
    "Finland": "102454443",
    "Brazil": "106057199",
    "Mexico": "101807712",
    "South Africa": "104035573",
    "Nigeria": "101314322",
    "Kenya": "101009733",
    "Sri Lanka": "101065882",
    "Bangladesh": "101056248",
    "Nepal": "101012061",
    "Pakistan": "101049155",
}

# Fallbacks used when a country is not in the tables above.
DEFAULT_INDEED_DOMAIN = "www.indeed.com"
DEFAULT_LINKEDIN_GEO_ID = ""

# Free-text country names typed by the user -> canonical dataset country.
COUNTRY_ALIASES: Dict[str, str] = {
    "usa": "United States",
    "us": "United States",
    "u.s.": "United States",
    "u.s.a.": "United States",
    "america": "United States",
    "united states of america": "United States",
    "uk": "United Kingdom",
    "u.k.": "United Kingdom",
    "britain": "United Kingdom",
    "great britain": "United Kingdom",
    "england": "United Kingdom",
    "scotland": "United Kingdom",
    "wales": "United Kingdom",
    "uae": "United Arab Emirates",
    "u.a.e.": "United Arab Emirates",
    "emirates": "United Arab Emirates",
    "dubai": "United Arab Emirates",
    "abu dhabi": "United Arab Emirates",
    "saudi": "Saudi Arabia",
    "ksa": "Saudi Arabia",
    "rsa": "South Africa",
    "nz": "New Zealand",
    "holland": "Netherlands",
    "the netherlands": "Netherlands",
    "republic of korea": "South Korea",
    "korea": "South Korea",
    "prc": "China",
    "mainland china": "China",
    "people's republic of china": "China",
    "uae dubai": "United Arab Emirates",
}

# The set of countries the UI offers in the job-scope picker.
SUPPORTED_COUNTRIES: List[str] = sorted(INDEED_DOMAINS.keys())


def _country_key(country: Optional[str]) -> str:
    """Normalises a country name for table lookups (case/space tolerant).

    Handles the abbreviations candidates actually type ("UAE", "UK", "USA")
    before falling back to a straight name match.
    """
    if not country:
        return ""
    cleaned = re.sub(r"\s+", " ", str(country)).strip()
    for known in INDEED_DOMAINS:
        if known.lower() == cleaned.lower():
            return known
    alias = COUNTRY_ALIASES.get(cleaned.lower())
    if alias:
        return alias
    return cleaned


def _tokens(text: Any) -> List[str]:
    """Lowercases and splits text into comparison tokens, dropping stopwords.

    Two-character tokens are kept deliberately — "hr", "ui", "ux" and "ai" are
    the most distinctive part of the roles that use them.
    """
    return [
        t for t in _TOKEN_RE.split(str(text).lower())
        if len(t) >= 2 and t not in _STOPWORDS
    ]


def load_dataset_jobs() -> List[Dict[str, Any]]:
    """Loads default sample jobs from local CSV dataset."""
    if not os.path.exists(DATA_PATH):
        print(f"sample_jobs.csv not found at {DATA_PATH}")
        return []
    try:
        df = pd.read_csv(DATA_PATH)
    except Exception as e:
        # A malformed row (e.g. an unquoted comma inside a salary figure) lands
        # here. Name the file and the reason so it is not mistaken for an empty
        # dataset.
        print(f"Could not parse {DATA_PATH}: {type(e).__name__}: {e}")
        return []

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        print(f"{DATA_PATH} is missing required column(s): {', '.join(missing)}")
        return []
    return df.to_dict(orient="records")


def _title_idf(jobs: List[Dict[str, Any]]) -> Dict[str, float]:
    """Builds an IDF table over job titles so common title words score lower."""
    global _idf_cache
    n = len(jobs)
    if _idf_cache is not None and _idf_cache[0] == n:
        return _idf_cache[1]

    doc_freq: Counter = Counter()
    for job in jobs:
        doc_freq.update(set(_tokens(job.get("job_title", ""))))

    idf = {tok: math.log(1.0 + n / df) for tok, df in doc_freq.items()}
    _idf_cache = (n, idf)
    return idf


def _score_job(
    job: Dict[str, Any],
    role_tokens: List[str],
    role_phrase: str,
    desired_level: Optional[str],
    idf: Dict[str, float],
    max_idf: float,
) -> float:
    """Scores one opening against a role title. Returns 0.0 for no overlap."""
    title_tokens = set(_tokens(job.get("job_title", "")))
    skill_tokens = set(_tokens(job.get("skills_required", "")))

    score = 0.0
    for tok in role_tokens:
        weight = idf.get(tok, max_idf)
        if tok in title_tokens:
            score += weight
        elif tok in skill_tokens:
            score += _SKILLS_WEIGHT * weight

    if score <= 0.0:
        return 0.0

    # Whole role name present in the title, e.g. "Data Analyst" in
    # "Business Data Analyst".
    if role_phrase and role_phrase in " ".join(_tokens(job.get("job_title", ""))):
        score += _PHRASE_BONUS * max_idf

    if desired_level and desired_level.lower() in str(job.get("experience_level", "")).lower():
        score += _SENIORITY_BONUS * max_idf

    return score


def build_search_links(
    job_title: str,
    location: str = "",
    country: str = "India",
) -> Dict[str, str]:
    """Generates direct live search links for LinkedIn and Indeed.

    The query is percent-encoded: titles such as "Finance Analyst - GST &
    Compliance" contain characters that would otherwise terminate the query
    string and silently drop the rest of the search terms.

    The target country picks the Indeed country domain and the LinkedIn
    geographic ID, so a candidate looking for jobs in the UAE does not end up
    on an India-only Indeed site.
    """
    query = quote_plus(f"{job_title} {location}".strip())
    key = _country_key(country)
    indeed_domain = INDEED_DOMAINS.get(key, DEFAULT_INDEED_DOMAIN)
    geo_id = LINKEDIN_GEO_IDS.get(key, DEFAULT_LINKEDIN_GEO_ID)

    linkedin_url = f"https://www.linkedin.com/jobs/search/?keywords={query}"
    if geo_id:
        linkedin_url += f"&geoId={geo_id}"
    return {
        "linkedin": linkedin_url,
        "indeed": f"https://{indeed_domain}/jobs?q={query}",
    }


def _with_search_links(
    job: Dict[str, Any],
    fallback_title: str,
    country: str = "India",
) -> Dict[str, Any]:
    """Copies a job record and attaches live LinkedIn/Indeed search URLs."""
    job_copy = dict(job)
    links = build_search_links(
        job.get("job_title", fallback_title),
        job.get("location", ""),
        country=job.get("country") or country,
    )
    job_copy["live_search_linkedin"] = links["linkedin"]
    job_copy["live_search_indeed"] = links["indeed"]
    return job_copy


def fetch_jobs_for_role(
    role_title: str,
    location_filter: Optional[str] = None,
    work_type_filter: Optional[str] = None,
    limit: int = 5,
    country_filter: Optional[str] = None,
    country: str = "India",
) -> List[Dict[str, Any]]:
    """
    Fetches job listings matching the specified role title, best match first.

    Openings are scored on IDF-weighted token overlap against the role title
    (see module docstring), then filtered by country, location and work
    arrangement. If nothing scores above zero, falls back to the leading
    openings in the dataset so the UI still has something to show.

    `country_filter` restricts results to openings tagged with that country
    ("all" or None means no restriction). `country` is the market the live
    search links should point at.
    """
    all_jobs = load_dataset_jobs()
    if not all_jobs:
        return []

    idf = _title_idf(all_jobs)
    max_idf = math.log(1.0 + len(all_jobs))

    role_tokens = _tokens(role_title)
    role_phrase = " ".join(role_tokens)
    desired_level = next(
        (lvl for tok, lvl in _SENIORITY_HINTS.items() if tok in role_tokens),
        None,
    )

    def _country_matches(job: Dict[str, Any]) -> bool:
        if not country_filter or country_filter.lower() == "all":
            return True
        target = _country_key(country_filter).lower()
        return _country_key(job.get("country", "")).lower() == target

    def _location_matches(job: Dict[str, Any]) -> bool:
        if not location_filter:
            return True
        return location_filter.lower() in str(job.get("location", "")).lower()

    def _work_type_matches(job: Dict[str, Any]) -> bool:
        if not work_type_filter or work_type_filter.lower() == "all":
            return True
        return work_type_filter.lower() in str(job.get("work_type", "")).lower()

    scored: List[Tuple[float, int, Dict[str, Any]]] = []
    for position, job in enumerate(all_jobs):
        # Country filter
        if not _country_matches(job):
            continue
        # Location filter
        if not _location_matches(job):
            continue
        # Work type filter
        if not _work_type_matches(job):
            continue

        score = _score_job(job, role_tokens, role_phrase, desired_level, idf, max_idf)
        if score > 0.0:
            # `position` keeps the sort stable and deterministic on ties.
            scored.append((score, position, job))

    if scored:
        scored.sort(key=lambda item: (-item[0], item[1]))
        return [_with_search_links(job, role_title, country) for _, _, job in scored[:limit]]

    # No scored matches — return leading general openings, honouring filters.
    fallback = []
    for job in all_jobs:
        if not _work_type_matches(job):
            continue
        if not _location_matches(job):
            continue
        if not _country_matches(job):
            continue
        fallback.append(_with_search_links(job, role_title, country))
        if len(fallback) >= limit:
            break
    return fallback


def fetch_all_ranked_jobs(
    top_roles: List[Dict[str, Any]],
    limit_per_role: int = 3,
    country_filter: Optional[str] = None,
    country: str = "India",
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Fetches job openings grouped by each ranked role in top_roles.
    Returns dictionary mapping role title to list of job records.
    """
    results = {}
    for role in top_roles:
        role_title = role.get("title", "")
        jobs = fetch_jobs_for_role(
            role_title,
            limit=limit_per_role,
            country_filter=country_filter,
            country=country,
        )
        results[role_title] = jobs
    return results


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  LIVE JOB FETCHING (Public JSON APIs + Optional Adzuna + Fallback)       ║
# ╚══════════════════════════════════════════════════════════════════════════╝

_LIVE_TIMEOUT_SEC = 5.0
_LIVE_CACHE_TTL_SEC = 300.0
_USER_AGENT = "SkillToJobMatcher/2.0 (Educational Career Platform)"

# Generic role words that must not carry a live job match on their own.
_GENERIC_ROLE_TOKENS = {
    "engineer", "developer", "manager", "analyst", "specialist", "executive",
    "associate", "officer", "assistant", "consultant", "coordinator", "lead",
    "senior", "junior", "staff", "head", "worker", "operator", "supervisor",
    "technician", "representative", "advisor", "administrator", "clerk",
}

# Jobicy `geo` parameter slugs for supported countries.
_JOBICY_GEO_MAP: Dict[str, str] = {
    "India": "india",
    "United States": "usa",
    "United Kingdom": "uk",
    "Canada": "canada",
    "Australia": "australia",
    "Germany": "germany",
    "France": "france",
    "Netherlands": "netherlands",
    "Spain": "spain",
    "Italy": "italy",
    "Poland": "poland",
    "Singapore": "singapore",
    "United Arab Emirates": "uae",
    "Japan": "japan",
    "Brazil": "brazil",
    "Mexico": "mexico",
    "New Zealand": "new-zealand",
    "Ireland": "ireland",
    "Switzerland": "switzerland",
}

# Adzuna ISO country codes for localized market queries (when API keys exist).
_ADZUNA_COUNTRY_CODES: Dict[str, str] = {
    "India": "in",
    "United Kingdom": "gb",
    "United States": "us",
    "Canada": "ca",
    "Australia": "au",
    "New Zealand": "nz",
    "Germany": "de",
    "France": "fr",
    "Netherlands": "nl",
    "Poland": "pl",
    "Brazil": "br",
    "Mexico": "mx",
    "South Africa": "za",
    "Singapore": "sg",
    "Switzerland": "ch",
    "Italy": "it",
    "Spain": "es",
}

_WORLDWIDE_MARKERS = ("worldwide", "anywhere", "global", "international")

_REGION_EXCLUSIONS: Dict[str, Tuple[str, ...]] = {
    "india": ("us only", "usa only", "u.s. only", "uk only", "eu/uk", "eu only", "europe only", "canada only", "australia only"),
}

# Cache: key -> (timestamp, list_of_normalized_jobs)
_live_cache: Dict[str, Tuple[float, List[Dict[str, Any]]]] = {}


def _clean_text(value: Any) -> str:
    """Decodes HTML entities, strips tags, and collapses whitespace."""
    if value is None:
        return ""
    text = html.unescape(str(value))
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _safe_http_url(url: Any) -> str:
    """Returns URL only if it uses http/https, otherwise '#'."""
    text = str(url or "").strip()
    if text.startswith("https://") or text.startswith("http://"):
        return text
    return "#"


def _format_date(raw: Any) -> str:
    """Normalizes ISO date strings or Unix timestamps to YYYY-MM-DD."""
    if raw is None or raw == "":
        return ""
    if isinstance(raw, (int, float)):
        try:
            return datetime.fromtimestamp(float(raw), tz=timezone.utc).strftime("%Y-%m-%d")
        except (ValueError, OSError, OverflowError):
            return ""
    text = str(raw).strip()
    if text.isdigit():
        try:
            return datetime.fromtimestamp(float(text), tz=timezone.utc).strftime("%Y-%m-%d")
        except (ValueError, OSError, OverflowError):
            return ""
    m = re.match(r"(\d{4}-\d{2}-\d{2})", text)
    return m.group(1) if m else text[:16]


def _http_get_json(url: str, timeout: float = _LIVE_TIMEOUT_SEC) -> Optional[Any]:
    """Fetches JSON from a URL with timeout; returns None on network/parse failure."""
    req = Request(url, headers={"User-Agent": _USER_AGENT, "Accept": "application/json"})
    try:
        with urlopen(req, timeout=timeout) as resp:
            if getattr(resp, "status", 200) != 200:
                return None
            return json.loads(resp.read().decode("utf-8", errors="ignore"))
    except (URLError, TimeoutError, ValueError, OSError):
        return None


def _format_salary_range(min_val: Any, max_val: Any, currency: Any, period: Any = "") -> str:
    """Formats numeric salary bounds into a readable string."""
    cur = _clean_text(currency) or ""
    try:
        lo = float(min_val) if min_val not in (None, "", 0, "0") else None
    except (ValueError, TypeError):
        lo = None
    try:
        hi = float(max_val) if max_val not in (None, "", 0, "0") else None
    except (ValueError, TypeError):
        hi = None
    if lo is None and hi is None:
        return "Not disclosed"
    fmt = lambda n: f"{int(n):,}" if n >= 100 else f"{n:g}"
    if lo is not None and hi is not None and hi != lo:
        span = f"{cur} {fmt(lo)}–{fmt(hi)}".strip()
    else:
        val = lo if lo is not None else hi
        span = f"{cur} {fmt(val)}".strip()
    per = _clean_text(period).lower()
    if per and per not in ("yearly", "annual", "year"):
        span += f"/{per}"
    return span


def _live_country_score(
    job_country: str,
    job_location: str,
    target_country: str,
    job_title: str = "",
) -> Optional[float]:
    """
    Checks if a live job is eligible for `target_country` and returns a relevance
    nudge (1.5 for exact country match, 0.2 for worldwide/regional remote, None to skip).
    """
    if not target_country or target_country.lower() == "all":
        return 0.0
    target_canon = _country_key(target_country).lower()
    haystack = f"{job_country} {job_location}".lower()
    title_low = job_title.lower()

    for excl in _REGION_EXCLUSIONS.get(target_canon, ()):
        if excl in haystack or excl in title_low:
            return None

    if target_canon in haystack:
        return 1.5
    # Check aliases mapping to the target country (e.g., "usa", "uk", "uae")
    for alias, canon in COUNTRY_ALIASES.items():
        if canon.lower() == target_canon and re.search(rf"\b{re.escape(alias)}\b", haystack):
            return 1.5
    if target_canon == "india" and any(m in haystack for m in ("apac", "asia")):
        return 0.6
    if any(m in haystack for m in _WORLDWIDE_MARKERS):
        return 0.2
    if haystack.strip() in ("remote", "remote job"):
        # Unspecified remote without country exclusion
        return 0.1
    return None


def _fetch_jobicy(role_title: str, target_country: str) -> List[Dict[str, Any]]:
    """Fetches live postings from Jobicy public API (no key required)."""
    role_toks = [t for t in _tokens(role_title) if t not in _GENERIC_ROLE_TOKENS]
    tag = quote_plus(role_toks[0] if role_toks else _tokens(role_title)[0]) if _tokens(role_title) else ""

    urls = []
    geo = _JOBICY_GEO_MAP.get(_country_key(target_country)) if target_country and target_country.lower() != "all" else None
    if geo and tag:
        urls.append(f"https://jobicy.com/api/v2/remote-jobs?count=50&geo={quote_plus(geo)}&tag={tag}")
    if tag:
        urls.append(f"https://jobicy.com/api/v2/remote-jobs?count=50&tag={tag}")
    else:
        urls.append("https://jobicy.com/api/v2/remote-jobs?count=50")

    raw_jobs: List[Dict[str, Any]] = []
    for url in urls:
        data = _http_get_json(url)
        if data and isinstance(data.get("jobs"), list):
            raw_jobs.extend(data["jobs"])
            if len(raw_jobs) >= 20:
                break

    out: List[Dict[str, Any]] = []
    for item in raw_jobs:
        geo_text = _clean_text(item.get("jobGeo")) or "Worldwide"
        skills = ", ".join(
            _clean_text(x) for x in (item.get("jobIndustry") or []) if _clean_text(x)
        ) or _clean_text(item.get("jobLevel")) or "See listing"
        jtype = _clean_text(item.get("jobType"))
        work_type = "Remote"
        if "hybrid" in jtype.lower():
            work_type = "Hybrid"
        out.append({
            "id": f"JOBICY-{item.get('id', '')}",
            "job_title": _clean_text(item.get("jobTitle")),
            "company": _clean_text(item.get("companyName")) or "Unknown Company",
            "location": geo_text,
            "work_type": work_type,
            "experience_level": _clean_text(item.get("jobLevel")) or "Any",
            "salary_range": _format_salary_range(
                item.get("salaryMin"), item.get("salaryMax"),
                item.get("salaryCurrency"), item.get("salaryPeriod"),
            ),
            "skills_required": skills,
            "apply_url": _safe_http_url(item.get("url")),
            "description": _clean_text(item.get("jobExcerpt")),
            "source": "Jobicy",
            "country": geo_text,
            "posted_date": _format_date(item.get("pubDate")),
            "is_live": True,
        })
    return out


def _fetch_himalayas(role_title: str) -> List[Dict[str, Any]]:
    """Fetches live postings from Himalayas public search API (no key required)."""
    q = quote_plus(role_title)
    data = _http_get_json(f"https://himalayas.app/jobs/api/search?q={q}&limit=25")
    if not data or not isinstance(data.get("jobs"), list):
        return []

    out: List[Dict[str, Any]] = []
    for item in data["jobs"]:
        locs = [c for c in (item.get("locationRestrictions") or []) if _clean_text(c)]
        loc_str = ", ".join(_clean_text(c) for c in locs) if locs else "Worldwide (Remote)"
        cats = item.get("categories") or item.get("parentCategories") or []
        skills = ", ".join(_clean_text(c) for c in cats[:6]) or "See listing"
        sen = ", ".join(_clean_text(s) for s in (item.get("seniority") or [])) or "Any"
        out.append({
            "id": f"HIM-{hash(item.get('guid') or item.get('title', '')) & 0xFFFFFF}",
            "job_title": _clean_text(item.get("title")),
            "company": _clean_text(item.get("companyName")) or "Unknown Company",
            "location": loc_str,
            "work_type": "Remote",
            "experience_level": sen,
            "salary_range": _format_salary_range(
                item.get("minSalary"), item.get("maxSalary"),
                item.get("currency"), item.get("salaryPeriod"),
            ),
            "skills_required": skills,
            "apply_url": _safe_http_url(item.get("applicationLink") or item.get("guid")),
            "description": _clean_text(item.get("excerpt")),
            "source": "Himalayas",
            "country": loc_str,
            "posted_date": _format_date(item.get("pubDate")),
            "is_live": True,
        })
    return out


def _fetch_arbeitnow() -> List[Dict[str, Any]]:
    """Fetches live postings from Arbeitnow public board API (no key required)."""
    data = _http_get_json("https://www.arbeitnow.com/api/job-board-api")
    if not data or not isinstance(data.get("data"), list):
        return []

    out: List[Dict[str, Any]] = []
    for item in data["data"][:150]:
        is_remote = bool(item.get("remote"))
        loc = _clean_text(item.get("location")) or ("Remote" if is_remote else "Europe")
        tags = [_clean_text(t) for t in (item.get("tags") or []) if _clean_text(t)]
        out.append({
            "id": f"ARB-{_clean_text(item.get('slug'))[:24]}",
            "job_title": _clean_text(item.get("title")),
            "company": _clean_text(item.get("company_name")) or "Unknown Company",
            "location": loc,
            "work_type": "Remote" if is_remote else "On-site",
            "experience_level": "Any",
            "salary_range": "Not disclosed",
            "skills_required": ", ".join(tags) if tags else "See listing",
            "apply_url": _safe_http_url(item.get("url")),
            "description": _clean_text(item.get("description"))[:240],
            "source": "Arbeitnow",
            "country": "Worldwide" if is_remote else loc,
            "posted_date": _format_date(item.get("created_at")),
            "is_live": True,
        })
    return out


def _fetch_remotive(role_title: str) -> List[Dict[str, Any]]:
    """Fetches live remote postings from Remotive public API (no key required)."""
    q = quote_plus(role_title)
    data = _http_get_json(f"https://remotive.com/api/remote-jobs?search={q}&limit=20")
    if not data or not isinstance(data.get("jobs"), list):
        return []

    out: List[Dict[str, Any]] = []
    for item in data["jobs"]:
        loc = _clean_text(item.get("candidate_required_location")) or "Worldwide"
        tags = [_clean_text(t) for t in (item.get("tags") or []) if _clean_text(t)]
        out.append({
            "id": f"REM-{item.get('id', '')}",
            "job_title": _clean_text(item.get("title")),
            "company": _clean_text(item.get("company_name")) or "Unknown Company",
            "location": loc,
            "work_type": "Remote",
            "experience_level": "Any",
            "salary_range": _clean_text(item.get("salary")) or "Not disclosed",
            "skills_required": ", ".join(tags[:8]) if tags else _clean_text(item.get("category")) or "See listing",
            "apply_url": _safe_http_url(item.get("url")),
            "description": _clean_text(item.get("description"))[:240],
            "source": "Remotive",
            "country": loc,
            "posted_date": _format_date(item.get("publication_date")),
            "is_live": True,
        })
    return out


def _fetch_adzuna(
    role_title: str,
    target_country: str,
    app_id: str,
    app_key: str,
) -> List[Dict[str, Any]]:
    """Fetches localized live postings from Adzuna when API credentials are configured."""
    if not app_id or not app_key:
        return []
    canon = _country_key(target_country) if target_country and target_country.lower() != "all" else "India"
    cc = _ADZUNA_COUNTRY_CODES.get(canon, "in")
    url = (
        f"https://api.adzuna.com/v1/api/jobs/{cc}/search/1"
        f"?app_id={quote_plus(app_id)}&app_key={quote_plus(app_key)}"
        f"&results_per_page=15&what={quote_plus(role_title)}&content-type=application/json"
    )
    data = _http_get_json(url)
    if not data or not isinstance(data.get("results"), list):
        return []

    currency = "INR" if cc == "in" else ""
    out: List[Dict[str, Any]] = []
    for item in data["results"]:
        title = _clean_text(item.get("title"))
        desc = _clean_text(item.get("description"))
        loc = _clean_text((item.get("location") or {}).get("display_name")) or canon
        company = _clean_text((item.get("company") or {}).get("display_name")) or "Company via Adzuna"
        cat = _clean_text((item.get("category") or {}).get("label"))
        hay = f"{title} {desc}".lower()
        work_type = "Remote" if "remote" in hay else ("Hybrid" if "hybrid" in hay else "On-site")
        out.append({
            "id": f"ADZ-{item.get('id', '')}",
            "job_title": title,
            "company": company,
            "location": loc,
            "work_type": work_type,
            "experience_level": "Any",
            "salary_range": _format_salary_range(item.get("salary_min"), item.get("salary_max"), currency),
            "skills_required": cat or "See full description",
            "apply_url": _safe_http_url(item.get("redirect_url")),
            "description": desc[:240],
            "source": "Adzuna",
            "country": canon,
            "posted_date": _format_date(item.get("created")),
            "is_live": True,
        })
    return out


def _gather_live_pool(
    role_title: str,
    target_country: str,
    adzuna_app_id: str = "",
    adzuna_app_key: str = "",
) -> List[Dict[str, Any]]:
    """Concurrently queries live job APIs with a 5-minute in-memory TTL cache."""
    cache_key = f"{role_title.lower().strip()}|{_country_key(target_country).lower()}|{bool(adzuna_app_id)}"
    now = time.time()
    cached = _live_cache.get(cache_key)
    if cached and (now - cached[0]) < _LIVE_CACHE_TTL_SEC:
        return cached[1]

    tasks = [
        lambda: _fetch_jobicy(role_title, target_country),
        lambda: _fetch_himalayas(role_title),
        lambda: _fetch_arbeitnow(),
        lambda: _fetch_remotive(role_title),
    ]
    if adzuna_app_id and adzuna_app_key:
        tasks.insert(0, lambda: _fetch_adzuna(role_title, target_country, adzuna_app_id, adzuna_app_key))

    pool: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=len(tasks)) as executor:
        futures = [executor.submit(fn) for fn in tasks]
        for fut in as_completed(futures):
            try:
                pool.extend(fut.result())
            except Exception:
                pass

    # Deduplicate by normalized (title, company) so punctuation/dash variants collapse
    seen = set()
    deduped: List[Dict[str, Any]] = []
    for job in pool:
        norm_title = re.sub(r"[^a-z0-9]+", " ", job.get("job_title", "").lower()).strip()
        norm_comp = re.sub(r"[^a-z0-9]+", " ", job.get("company", "").lower()).strip()
        key = (norm_title, norm_comp)
        if not norm_title or key in seen:
            continue
        seen.add(key)
        deduped.append(job)

    if deduped:
        _live_cache[cache_key] = (now, deduped)
    return deduped


def _score_live_relevance(
    job: Dict[str, Any],
    role_tokens: List[str],
    role_phrase: str,
    desired_level: Optional[str],
    idf: Dict[str, float],
    max_idf: float,
) -> float:
    """
    Scores a live job listing with strict title relevance so broad API keyword
    matches in descriptions (e.g. 'Office Assistant' for 'Data Analyst') or
    tangential single-word matches ('Data Center Design Lead') are rejected.
    """
    title_tokens = set(_tokens(job.get("job_title", "")))
    if not title_tokens:
        return 0.0

    skill_tokens = set(_tokens(job.get("skills_required", "")))
    all_job_tokens = title_tokens | skill_tokens

    distinctive = [t for t in role_tokens if t not in _GENERIC_ROLE_TOKENS]
    phrase_hit = bool(role_phrase and role_phrase in " ".join(_tokens(job.get("job_title", ""))))

    if distinctive:
        if not phrase_hit and not any(t in title_tokens for t in distinctive):
            return 0.0
    elif not all(t in title_tokens for t in role_tokens):
        return 0.0

    # For multi-token role titles (e.g. "Data Analyst"), require either phrase match
    # or >= 2 role tokens present across title/skills so "Data Center..." isn't a false hit.
    if len(role_tokens) >= 2 and not phrase_hit:
        matched_count = sum(1 for t in role_tokens if t in all_job_tokens)
        if matched_count < 2:
            return 0.0

    return _score_job(job, role_tokens, role_phrase, desired_level, idf, max_idf)


def fetch_live_jobs_for_role(
    role_title: str,
    location_filter: Optional[str] = None,
    work_type_filter: Optional[str] = None,
    limit: int = 5,
    country_filter: Optional[str] = None,
    country: str = "India",
    adzuna_app_id: Optional[str] = None,
    adzuna_app_key: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """
    Fetches live current openings from public JSON APIs (and Adzuna if keys are
    available), ranks them by IDF relevance, and pads any shortfall with curated
    sample_jobs.csv entries so the UI always remains functional offline or for
    specialized local roles.

    Returns (jobs_list, stats_dict) where stats_dict has {'live_count', 'sample_count'}.
    """
    app_id = (adzuna_app_id if adzuna_app_id is not None else os.environ.get("ADZUNA_APP_ID", "")).strip()
    app_key = (adzuna_app_key if adzuna_app_key is not None else os.environ.get("ADZUNA_APP_KEY", "")).strip()

    target_market = country_filter if (country_filter and country_filter.lower() != "all") else country
    live_pool = _gather_live_pool(role_title, target_market, app_id, app_key)
    sample_pool = load_dataset_jobs()

    combined_for_idf = live_pool + sample_pool
    n = max(1, len(combined_for_idf))
    doc_freq: Counter = Counter()
    for job in combined_for_idf:
        doc_freq.update(set(_tokens(job.get("job_title", ""))))
    idf = {tok: math.log(1.0 + n / df) for tok, df in doc_freq.items()}
    max_idf = math.log(1.0 + n)

    role_tokens = _tokens(role_title)
    role_phrase = " ".join(role_tokens)
    desired_level = next(
        (lvl for tok, lvl in _SENIORITY_HINTS.items() if tok in role_tokens),
        None,
    )

    def _matches_loc_and_type(job: Dict[str, Any]) -> bool:
        if location_filter and location_filter.lower() not in str(job.get("location", "")).lower():
            return False
        if work_type_filter and work_type_filter.lower() != "all":
            if work_type_filter.lower() not in str(job.get("work_type", "")).lower():
                return False
        return True

    scored_live: List[Tuple[float, int, Dict[str, Any]]] = []
    for idx, job in enumerate(live_pool):
        if not _matches_loc_and_type(job):
            continue
        country_nudge = _live_country_score(
            job.get("country", ""),
            job.get("location", ""),
            country_filter or "All",
            job.get("job_title", ""),
        )
        if country_nudge is None:
            continue
        rel = _score_live_relevance(job, role_tokens, role_phrase, desired_level, idf, max_idf)
        if rel <= 0.0:
            continue
        total = rel + (country_nudge * max_idf)
        scored_live.append((total, idx, job))

    scored_live.sort(key=lambda item: (-round(item[0], 4), -(int(item[2].get("posted_date", "").replace("-", "") or 0)), item[1]))
    results: List[Dict[str, Any]] = []
    seen_keys = set()

    for _, _, job in scored_live[:limit]:
        key = (job.get("job_title", "").lower(), job.get("company", "").lower())
        seen_keys.add(key)
        results.append(_with_search_links(job, role_title, country))

    live_count = len(results)
    if len(results) < limit:
        needed = limit - len(results)
        sample_matches = fetch_jobs_for_role(
            role_title,
            location_filter=location_filter,
            work_type_filter=work_type_filter,
            limit=limit,
            country_filter=country_filter,
            country=country,
        )
        for job in sample_matches:
            key = (str(job.get("job_title", "")).lower(), str(job.get("company", "")).lower())
            if key in seen_keys:
                continue
            seen_keys.add(key)
            job_copy = dict(job)
            job_copy["is_live"] = False
            job_copy["posted_date"] = ""
            results.append(job_copy)
            needed -= 1
            if needed <= 0:
                break

    stats = {"live_count": live_count, "sample_count": len(results) - live_count}
    return results, stats
