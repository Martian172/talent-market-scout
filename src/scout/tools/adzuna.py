"""Adzuna job-search client and the search_jobs @tool, with caching and backoff.

Only the job search endpoint is ever called. Adzuna's histogram, history, top-companies
and other analytics endpoints are an off-the-shelf labour-market product, which the
assessment forbids as the core, so this module has no way to reach them.
"""

from __future__ import annotations

import hashlib
import html
import json
import math
import os
import re
import ssl
import tempfile
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from tenacity import Retrying, retry_if_exception_type, stop_after_attempt, wait_exponential

from scout.config import (
    DEFAULT_MAX_API_CALLS_PER_RUN,
    DESCRIPTION_MAX_CHARS,
    HTTP_MAX_ATTEMPTS,
    HTTP_TIMEOUT_S,
    MAX_DAYS_OLD,
    validate_env,
)
from scout.schemas import Posting

# The one endpoint this project uses. Country and page sit in the path.
SEARCH_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
MAX_RESULTS_PER_PAGE = 50  # Adzuna's upper limit per page.
# Marks a tool error that no retry or broader search can fix (bad key, call cap used up,
# unsupported country). The agent and the coverage check both look for it.
STOP_SEARCHING = "Stop searching"
CACHE_TTL_S = 24 * 60 * 60  # Postings change daily; a day-old copy is fine for development.
DEFAULT_CACHE_DIR = Path(".cache") / "adzuna"

# Countries Adzuna's jobs API covers, with the currency its salaries are quoted in.
SUPPORTED_COUNTRIES: dict[str, str] = {
    "at": "EUR",
    "au": "AUD",
    "be": "EUR",
    "br": "BRL",
    "ca": "CAD",
    "ch": "CHF",
    "de": "EUR",
    "es": "EUR",
    "fr": "EUR",
    "gb": "GBP",
    "in": "INR",
    "it": "EUR",
    "mx": "MXN",
    "nl": "EUR",
    "nz": "NZD",
    "pl": "PLN",
    "sg": "SGD",
    "us": "USD",
    "za": "ZAR",
}


# --- Location -> country -------------------------------------------------------------------

# Checked in this order: a country name beats a US state, which beats a city, so
# "Paris, Texas" is the US and "Birmingham, UK" is Great Britain.
_COUNTRY_NAMES: dict[str, str] = {
    "india": "in",
    "united states": "us",
    "united states of america": "us",
    "usa": "us",
    "us": "us",
    "america": "us",
    "united kingdom": "gb",
    "uk": "gb",
    "great britain": "gb",
    "britain": "gb",
    "england": "gb",
    "scotland": "gb",
    "wales": "gb",
    "northern ireland": "gb",
    "australia": "au",
    "austria": "at",
    "belgium": "be",
    "brazil": "br",
    "canada": "ca",
    "switzerland": "ch",
    "germany": "de",
    "spain": "es",
    "france": "fr",
    "italy": "it",
    "mexico": "mx",
    "netherlands": "nl",
    "new zealand": "nz",
    "poland": "pl",
    "singapore": "sg",
    "south africa": "za",
}
US_STATES = (
    "alabama alaska arizona arkansas california colorado connecticut delaware florida "
    "georgia hawaii idaho illinois indiana iowa kansas kentucky louisiana maine maryland "
    "massachusetts michigan minnesota mississippi missouri montana nebraska nevada "
    "ohio oklahoma oregon pennsylvania tennessee texas utah vermont virginia washington "
    "wisconsin wyoming"
).split() + [
    "new hampshire",
    "new jersey",
    "new mexico",
    "new york state",
    "north carolina",
    "north dakota",
    "rhode island",
    "south carolina",
    "south dakota",
    "west virginia",
]
_CITIES: dict[str, str] = {
    **dict.fromkeys(
        [
            "bangalore",
            "bengaluru",
            "mumbai",
            "bombay",
            "delhi",
            "new delhi",
            "gurgaon",
            "gurugram",
            "noida",
            "hyderabad",
            "chennai",
            "pune",
            "kolkata",
            "ahmedabad",
            "jaipur",
            "kochi",
        ],
        "in",
    ),
    **dict.fromkeys(
        [
            "new york",
            "nyc",
            "san francisco",
            "los angeles",
            "austin",
            "dallas",
            "houston",
            "seattle",
            "boston",
            "chicago",
            "atlanta",
            "denver",
            "miami",
        ],
        "us",
    ),
    **dict.fromkeys(
        ["london", "manchester", "birmingham", "edinburgh", "glasgow", "leeds", "bristol"], "gb"
    ),
    **dict.fromkeys(["sydney", "melbourne", "brisbane", "perth"], "au"),
    **dict.fromkeys(["toronto", "vancouver", "montreal"], "ca"),
    **dict.fromkeys(["berlin", "munich", "hamburg", "frankfurt"], "de"),
    "paris": "fr",
    "amsterdam": "nl",
    "vienna": "at",
    "brussels": "be",
    **dict.fromkeys(["madrid", "barcelona"], "es"),
    **dict.fromkeys(["milan", "rome"], "it"),
    **dict.fromkeys(["zurich", "geneva"], "ch"),
    **dict.fromkeys(["sao paulo", "rio de janeiro"], "br"),
    "mexico city": "mx",
    **dict.fromkeys(["auckland", "wellington"], "nz"),
    **dict.fromkeys(["warsaw", "krakow"], "pl"),
    **dict.fromkeys(["johannesburg", "cape town"], "za"),
}
_LOCATION_TIERS: tuple[Mapping[str, str], ...] = (
    _COUNTRY_NAMES,
    dict.fromkeys(US_STATES, "us"),
    _CITIES,
)


def _plain(text: str) -> str:
    """Lowercase, with punctuation turned into single spaces, for whole-word matching."""
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text.casefold()).split())


def country_for_location(location: str | None) -> str | None:
    """Best-effort Adzuna country code for a place name, or None if unknown.

    None is a signal, not a failure: the clarify step asks the user instead of guessing.
    """
    text = f" {_plain(location or '')} "
    if not text.strip():
        return None
    for table in _LOCATION_TIERS:
        # Longest names first, so "new delhi" is tried before "delhi".
        for name in sorted(table, key=len, reverse=True):
            if f" {name} " in text:
                return table[name]
    return None


def currency_for(country_code: str | None) -> str | None:
    """The currency Adzuna quotes salaries in for a country, or None if unsupported."""
    return SUPPORTED_COUNTRIES.get((country_code or "").strip().lower())


# --- Errors ----------------------------------------------------------------------------------


class AdzunaError(Exception):
    """Base for every failure this module raises. Messages never contain credentials."""


class AuthError(AdzunaError):
    """Bad or missing Adzuna keys. Never retried: retrying cannot fix a wrong key."""


class CallCapReached(AdzunaError):
    """The per-run call budget is spent, so no request was sent."""


class UnsupportedCountry(AdzunaError):
    """The country code is not one Adzuna covers."""


class AdzunaHTTPError(AdzunaError):
    """Any other failure: a 4xx, a bad response, or a 429/5xx/timeout after all retries."""


class _Transient(AdzunaError):
    """A failure worth retrying (429, 5xx, timeout, network). Internal to the retry loop."""


# --- Normalising one posting -----------------------------------------------------------------

_TAG = re.compile(r"<[^>]+>")


def _clean_text(value: Any) -> str:
    """Strip HTML tags (Adzuna wraps matched words in <strong>) and decode entities."""
    if value is None:
        return ""
    return " ".join(html.unescape(_TAG.sub(" ", str(value))).split())


def _display_name(value: Any) -> str | None:
    """Adzuna nests company and location as {"display_name": ...}."""
    if isinstance(value, Mapping):
        return _clean_text(value.get("display_name")) or None
    return None


def _to_float(value: Any) -> float | None:
    """A finite number, or None. Adzuna sends numbers, but strings are tolerated."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _to_bool(value: Any) -> bool:
    """Adzuna sends salary_is_predicted as 0/1 or "0"/"1"."""
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes"}
    return bool(value)


def _truncate(text: str, limit: int = DESCRIPTION_MAX_CHARS) -> str:
    """Keep descriptions short so batches stay inside the model's context window."""
    if len(text) <= limit:
        return text
    return text[: limit - 1].rstrip() + "…"


def normalise(raw: Mapping[str, Any], source_query: str = "") -> Posting:
    """Turn one raw Adzuna result into a Posting.

    Raises ValueError (pydantic's ValidationError is one) when the id, title or created
    date is missing or unreadable; the caller skips that posting and counts it.
    """
    posting_id = str(raw.get("id") or "").strip()
    title = _clean_text(raw.get("title"))
    if not posting_id or not title or not raw.get("created"):
        raise ValueError("posting is missing its id, title or created date")
    return Posting(
        id=posting_id,
        title=title,
        company=_display_name(raw.get("company")),
        location=_display_name(raw.get("location")),
        created=raw["created"],
        description=_truncate(_clean_text(raw.get("description"))),
        salary_min=_to_float(raw.get("salary_min")),
        salary_max=_to_float(raw.get("salary_max")),
        salary_is_predicted=_to_bool(raw.get("salary_is_predicted")),
        contract_type=_clean_text(raw.get("contract_type")) or None,
        url=str(raw.get("redirect_url") or ""),
        source_query=source_query,
    )


# --- The client ------------------------------------------------------------------------------


_SSL: ssl.SSLContext | None = None


def _ssl_context() -> ssl.SSLContext:
    """Load CA certificates once; doing it per client costs ~0.6 s, and runs make a client each."""
    global _SSL
    if _SSL is None:
        _SSL = httpx.create_ssl_context()
    return _SSL


@dataclass
class SearchResult:
    """One page of search results, already normalised."""

    postings: list[Posting]
    total_count: int  # Adzuna's count of all matches, across every page.
    skipped: int  # Results dropped because they could not be normalised.
    from_cache: bool
    page: int


class AdzunaClient:
    """HTTP client for the job search endpoint, with a disk cache, retries and a call cap.

    Create one client per run: `calls_made` is that run's budget, so two users of the web
    app never share a counter.
    """

    def __init__(
        self,
        app_id: str,
        app_key: str,
        *,
        cache_dir: Path | None = DEFAULT_CACHE_DIR,
        max_calls: int = DEFAULT_MAX_API_CALLS_PER_RUN,
        timeout_s: float = HTTP_TIMEOUT_S,
        max_attempts: int = HTTP_MAX_ATTEMPTS,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._app_id = app_id
        self._app_key = app_key
        self.cache_dir = cache_dir  # None turns the cache off (used to record fixtures).
        self.max_calls = max_calls
        self.max_attempts = max_attempts
        self.calls_made = 0
        self._sleep = sleep
        self._clock = clock
        self._http = httpx.Client(
            timeout=timeout_s, headers={"Accept": "application/json"}, verify=_ssl_context()
        )

    @classmethod
    def from_env(cls, **kwargs: Any) -> AdzunaClient:
        """Build a client from validated settings (fails loudly if keys are missing)."""
        settings = validate_env()
        kwargs.setdefault("max_calls", settings.max_api_calls_per_run)
        return cls(settings.adzuna_app_id, settings.adzuna_app_key, **kwargs)

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> AdzunaClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def redact(self, text: str) -> str:
        """Remove the credentials from any text before it is stored or shown."""
        for secret in (self._app_key, self._app_id):
            if secret:
                text = text.replace(secret, "***")
        return text

    # Public API -------------------------------------------------------------------------

    def search(
        self,
        country: str,
        what: str,
        where: str | None = None,
        max_days_old: int = MAX_DAYS_OLD,
        page: int = 1,
        results_per_page: int = MAX_RESULTS_PER_PAGE,
    ) -> SearchResult:
        """Fetch one page of postings and normalise them. Raises AdzunaError on failure."""
        data, from_cache = self.fetch_raw(
            country, what, where, max_days_old, page, results_per_page
        )
        postings: list[Posting] = []
        skipped = 0
        results = data.get("results")
        for raw in results if isinstance(results, list) else []:
            try:
                postings.append(normalise(raw, source_query=what.strip()))
            except (ValueError, TypeError, AttributeError):
                skipped += 1
        # Only `results` and `count` are read. The response's `mean` salary is Adzuna's own
        # statistic, an off-the-shelf figure, so it is deliberately ignored.
        total = data.get("count")
        return SearchResult(
            postings=postings,
            total_count=total if isinstance(total, int) and total >= 0 else len(postings),
            skipped=skipped,
            from_cache=from_cache,
            page=page,
        )

    def fetch_raw(
        self,
        country: str,
        what: str,
        where: str | None = None,
        max_days_old: int = MAX_DAYS_OLD,
        page: int = 1,
        results_per_page: int = MAX_RESULTS_PER_PAGE,
    ) -> tuple[dict[str, Any], bool]:
        """The raw JSON for one page, from the cache if fresh. Returns (data, from_cache)."""
        country = country.strip().lower()
        if country not in SUPPORTED_COUNTRIES:
            raise UnsupportedCountry(
                f"Adzuna does not cover country code {country!r}; "
                f"supported: {', '.join(sorted(SUPPORTED_COUNTRIES))}."
            )
        if not what.strip():
            raise AdzunaHTTPError("a job title to search for is required.")
        if page < 1 or max_days_old < 1 or not 1 <= results_per_page <= MAX_RESULTS_PER_PAGE:
            raise AdzunaHTTPError(
                "page and max_days_old must be 1 or more, and results_per_page 1-50."
            )
        params: dict[str, Any] = {
            "what": what.strip(),
            "max_days_old": max_days_old,
            "results_per_page": results_per_page,
        }
        if where and where.strip():
            params["where"] = where.strip()

        cache_path = self._cache_path(country, page, params)
        cached = self._read_cache(cache_path)
        if cached is not None:
            return cached, True
        data = self._get_with_retries(country, page, params)
        self._write_cache(cache_path, country, page, params, data)
        return data, False

    # HTTP with retries -------------------------------------------------------------------

    def _get_with_retries(self, country: str, page: int, params: dict[str, Any]) -> dict:
        retrying = Retrying(
            stop=stop_after_attempt(self.max_attempts),
            # Waits 1 s, then 2 s (4 s would follow a fourth attempt; capped there).
            wait=wait_exponential(multiplier=1, min=1, max=4),
            retry=retry_if_exception_type(_Transient),
            sleep=self._sleep,
            reraise=True,
        )
        try:
            return retrying(self._get_once, country, page, params)
        except _Transient as exc:
            raise AdzunaHTTPError(
                f"Adzuna search failed after {self.max_attempts} attempts: {exc}"
            ) from None

    def _get_once(self, country: str, page: int, params: dict[str, Any]) -> dict:
        """One HTTP request. Every error message is written here, never copied from httpx,
        because httpx's messages include the full URL and so the app_key."""
        if self.calls_made >= self.max_calls:
            raise CallCapReached(
                f"the per-run cap of {self.max_calls} Adzuna calls is used up; no request was sent."
            )
        self.calls_made += 1
        url = SEARCH_URL.format(country=country, page=page)
        query = {**params, "app_id": self._app_id, "app_key": self._app_key}
        where = f"{country}/page {page}"
        try:
            response = self._http.get(url, params=query)
        except httpx.TimeoutException:
            raise _Transient(f"request timed out ({where})") from None
        except httpx.TransportError as exc:
            raise _Transient(f"network error {type(exc).__name__} ({where})") from None

        status = response.status_code
        if status in (401, 403):
            raise AuthError(
                f"Adzuna rejected the API keys (HTTP {status}). "
                "Check ADZUNA_APP_ID and ADZUNA_APP_KEY in .env."
            )
        if status == 429 or status >= 500:
            raise _Transient(f"HTTP {status} ({where})")
        if status != 200:
            raise AdzunaHTTPError(f"Adzuna returned HTTP {status} ({where}).")
        try:
            data = response.json()
        except ValueError:
            raise AdzunaHTTPError(
                f"Adzuna returned a response that is not JSON ({where})."
            ) from None
        if not isinstance(data, dict):
            raise AdzunaHTTPError(f"Adzuna returned unexpected JSON ({where}).")
        return self._scrub(data)

    def _scrub(self, data: Any) -> Any:
        """Remove our credentials from a response before anything else sees it.

        Adzuna echoes the app_id back inside each result's redirect_url, so without this
        the id would reach the cache, every Posting.url, fixtures and saved briefs.
        Only text values are changed, never field names: a text-wide replace could turn
        the "id" field itself into "***" if a credential were short or unlucky.
        """
        if isinstance(data, dict):
            return {key: self._scrub(value) for key, value in data.items()}
        if isinstance(data, list):
            return [self._scrub(value) for value in data]
        if isinstance(data, str):
            return self.redact(data)
        return data

    # Disk cache ------------------------------------------------------------------------

    def _cache_path(self, country: str, page: int, params: dict[str, Any]) -> Path | None:
        """Key = the search itself, never the credentials, so cache files hold no secrets."""
        if self.cache_dir is None:
            return None
        key = {"country": country, "page": page, **params}
        for name in ("what", "where"):
            if name in key:
                key[name] = key[name].casefold()
        digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def _read_cache(self, path: Path | None) -> dict | None:
        """A fresh cached response, or None if missing, expired or unreadable."""
        if path is None or not path.exists():
            return None
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
            if self._clock() - float(entry["fetched_at"]) > CACHE_TTL_S:
                return None
            data = entry["response"]
        except (OSError, ValueError, KeyError, TypeError):
            return None  # A corrupt file is treated as a miss and overwritten.
        return data if isinstance(data, dict) else None

    def _write_cache(
        self,
        path: Path | None,
        country: str,
        page: int,
        params: dict[str, Any],
        data: dict,
    ) -> None:
        """Write via a temp file and rename, so a crash never leaves half a file."""
        if path is None:
            return
        entry = {
            "fetched_at": self._clock(),
            "request": {"country": country, "page": page, **params},
            "response": data,
        }
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(entry, handle, ensure_ascii=False)
            os.replace(tmp, path)
        except OSError:
            pass  # The cache only saves quota; a failed write must not fail the search.


# --- The LangChain tool ----------------------------------------------------------------------

_default_client: AdzunaClient | None = None


def _client_from(config: RunnableConfig | None) -> AdzunaClient:
    """The run's client from the graph config; otherwise one shared client from .env."""
    client = ((config or {}).get("configurable") or {}).get("adzuna_client")
    if isinstance(client, AdzunaClient):
        return client
    global _default_client
    if _default_client is None:
        _default_client = AdzunaClient.from_env()
    return _default_client


def _summary(title: str, location: str, country: str, result: SearchResult) -> str:
    """A short text for the model: enough to decide the next call, small enough to be cheap."""
    place = f"{location} ({country})" if location else f"all of {country}"
    parts = [
        f"{len(result.postings)} postings for '{title}' in {place}, page {result.page}; "
        f"{result.total_count} total matches"
    ]
    if result.skipped:
        parts.append(f"{result.skipped} skipped as malformed")
    if result.from_cache:
        parts.append("from cache")
    text = "; ".join(parts) + "."
    if result.page * MAX_RESULTS_PER_PAGE < result.total_count:
        text += f" More pages available (next: page {result.page + 1})."
    if not result.postings:
        return text + " Try a broader title or a wider location."
    titles = list(dict.fromkeys(p.title for p in result.postings))[:5]
    return text + " Sample titles: " + "; ".join(titles) + "."


@tool(response_format="content_and_artifact", parse_docstring=True)
def search_jobs(
    title: str,
    country_code: str,
    config: RunnableConfig,
    location: str = "",
    max_days_old: int = MAX_DAYS_OLD,
    page: int = 1,
) -> tuple[str, list[Posting]]:
    """Search live job postings on Adzuna. Returns one page of up to 50 postings.

    Args:
        title: Job title to search for, e.g. "data analyst".
        country_code: Two-letter lowercase Adzuna country code, e.g. "in" or "us".
        location: City or region within the country, e.g. "Bangalore"; empty for the
            whole country.
        max_days_old: Only postings created within this many days.
        page: Results page, starting at 1. Ask for the next page only if more are needed.
    """
    try:
        client = _client_from(config)
    except Exception as exc:  # Missing keys: say so, never crash the graph.
        return f"ERROR: the jobs API is not configured: {exc} {STOP_SEARCHING}.", {"stop": "config"}
    try:
        result = client.search(
            country=country_code,
            what=title,
            where=location or None,
            max_days_old=max_days_old,
            page=page,
        )
    # Errors no further search can fix: the text tells the model, and the artifact tells
    # the graph, as a typed {"stop": kind} that routing reads instead of the text.
    except AuthError as exc:
        return f"ERROR: {exc} {STOP_SEARCHING}.", {"stop": "auth"}
    except CallCapReached as exc:
        return (
            f"ERROR: {exc} {STOP_SEARCHING} and use the postings already found.",
            {"stop": "budget"},
        )
    except UnsupportedCountry as exc:
        return f"ERROR: {exc} {STOP_SEARCHING}.", {"stop": "unsupported_country"}
    except AdzunaError as exc:
        return f"ERROR: {exc} You may retry once or try a different title.", []
    except Exception as exc:  # The tool never raises; the graph records the error instead.
        return f"ERROR: unexpected {type(exc).__name__}: {client.redact(str(exc))}", []
    return _summary(title, location, country_code.strip().lower(), result), result.postings
