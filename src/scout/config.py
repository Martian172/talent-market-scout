"""Environment loading, start-up validation, and every tunable threshold in one place."""

from __future__ import annotations

import os
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass

from dotenv import load_dotenv

# --- Environment variables -------------------------------------------------------------

# Without these the agent cannot fetch postings or call the main model, so start-up fails.
REQUIRED_ENV_VARS: tuple[str, ...] = ("ADZUNA_APP_ID", "ADZUNA_APP_KEY", "GOOGLE_API_KEY")

# Defaults for optional settings. Model ids use init_chat_model's "provider:model" form.
# Groq is the main model: it answers in 1-2 s, where Gemini 3.8 Flash on the free tier
# often ran out of daily quota or hung for 30 s and more. Gemini Flash-Lite stays as the
# batch model and as the fallback, so a Groq outage still finishes the run.
DEFAULT_LLM_MODEL = "groq:openai/gpt-oss-120b"
DEFAULT_BATCH_MODEL = "google_genai:gemini-3.5-flash-lite"
DEFAULT_FALLBACK_MODEL = "google_genai:gemini-3.5-flash-lite"
DEFAULT_LLM_MAX_CONCURRENCY = 2  # Free tiers have low per-minute limits.
DEFAULT_MAX_API_CALLS_PER_RUN = 20  # Protects Adzuna's ~1,000 calls/month free quota.

# --- Search and coverage ---------------------------------------------------------------

MIN_RELEVANT_POSTINGS = 30  # Below this, percentiles and skill shares are too noisy.
MAX_BROADEN_RETRIES = 2  # The assessment caps the "fetch again" loop at two retries.
TARGET_POSTINGS = 80  # Plan targets 50-100; 80 leaves room for the relevance filter.
MAX_DAYS_OLD = 30  # First search covers the last month of postings.
BROADEN_MAX_DAYS_OLD = 60  # Retry 1 stretches the date range to two months.
MAX_CLARIFY_ROUNDS = 2  # First questions plus one follow-up for vague answers.
TITLE_MATCH_THRESHOLD = 80  # rapidfuzz score (0-100) for a title to count as relevant.

# --- Batching ----------------------------------------------------------------------------

BATCH_THRESHOLD = 200  # Above this many postings, split analysis into batches.
BATCH_SIZE = 50  # Postings per batch, small enough for the batch model's context.
DESCRIPTION_MAX_CHARS = 600  # Trim descriptions before sending them to the LLM.

# --- HTTP ------------------------------------------------------------------------------

HTTP_TIMEOUT_S = 10  # Fail fast; the retry handles slow responses.
HTTP_MAX_ATTEMPTS = 3  # Waits 1s then 2s between tries, then give up and record the error.

# --- Salary normalisation --------------------------------------------------------------

HOURS_PER_YEAR = 2080  # 40 hours x 52 weeks.
DAYS_PER_YEAR = 260  # 5 working days x 52 weeks.
MONTHS_PER_YEAR = 12
WEEKS_PER_YEAR = 52
OUTLIER_IQR_FACTOR = 1.5  # Tukey's rule: drop salaries outside 1.5 x IQR.
OUTLIER_MIN_VALUES = 4  # Quartiles of fewer values are too unstable to judge outliers.

# Fixed exchange rates, so a brief is reproducible and the rate used can be quoted.
# Source: European Central Bank euro reference rates (units of each currency per 1 EUR),
# published 2026-12-11, covering every currency of an Adzuna country.
FX_RATES_AS_OF = "2026-12-11"
ECB_PER_EUR: dict[str, float] = {
    "EUR": 1.0,
    "USD": 1.0820,
    "GBP": 0.83505,
    "INR": 100.0040,
    "AUD": 1.6561,
    "BRL": 6.2078,
    "CAD": 1.5524,
    "CHF": 0.9297,
    "MXN": 21.5423,
    "NZD": 2.0065,
    "PLN": 4.4675,
    "SGD": 1.4024,
    "ZAR": 18.9058,
}
# The same table as US dollars per one unit of each currency.
FX_RATES_TO_USD: dict[str, float] = {
    code: ECB_PER_EUR["USD"] / per_eur for code, per_eur in ECB_PER_EUR.items()
}

# Lowest and highest plausible full-time annual pay, in local currency. Hourly, daily,
# weekly and monthly ranges are derived from these, so the size of a figure can reveal its
# pay period when the posting does not say. Wide on purpose: they only reject the absurd.
PAY_ANNUAL_RANGE: dict[str, tuple[float, float]] = {
    "USD": (15_000, 1_000_000),
    "CAD": (20_000, 1_000_000),
    "AUD": (25_000, 1_000_000),
    "NZD": (25_000, 800_000),
    "GBP": (12_000, 800_000),
    "EUR": (12_000, 800_000),
    "CHF": (25_000, 1_000_000),
    "SGD": (15_000, 1_000_000),
    "INR": (150_000, 50_000_000),  # 1.5 lakh to 5 crore a year.
    "BRL": (15_000, 3_000_000),
    "MXN": (60_000, 10_000_000),
    "PLN": (30_000, 2_000_000),
    "ZAR": (40_000, 6_000_000),
}

# --- Skills ------------------------------------------------------------------------------

SKILL_MERGE_THRESHOLD = 90  # rapidfuzz ratio for two spellings to count as one skill.
SKILL_MERGE_MIN_CHARS = 4  # Shorter names (R, C, SQL, AWS) are only merged by synonym.

# --- Confidence tags (High / Medium / Low) ---------------------------------------------

HIGH_MIN_POSTINGS = 30  # High needs at least this many supporting postings...
HIGH_MIN_SKILL_SHARE = 0.40  # ...and, for skills, the skill appears in 40%+ of them...
HIGH_MIN_DISCLOSED_SALARIES = 20  # ...and, for pay, 20+ disclosed, non-predicted salaries...
HIGH_MAX_IQR_SPREAD = 0.50  # ...with a P25-P75 spread under 50% of the median.
MEDIUM_MIN_POSTINGS = 10  # 10-29 postings (or 30+ with a mixed signal) is Medium.

# --- Hiring outlook (demand signals used as proxies for supply) ------------------------

# Postings show demand, not supply, so each rule reads a demand signal as a hint about
# how hard the role is to fill. Checked in order: Hard to fill, then Competitive.
STALE_DAYS = 21  # A posting still listed after three weeks counts as a role staying open...
STALE_SHARE = 0.40  # ...and 40%+ of them is Hard to fill. In a 30-day search a steady flow
# of postings leaves about 30% (9 of 30 days) older than 21 days; well above that means
# postings are piling up rather than being filled.
NICHE_MAX_POSTINGS = 15  # Under 15 relevant postings even after broadening (or after the
# relevance check removed most of them): a rare role with a small, specialist talent
# pool, so Hard to fill.
COMPETITIVE_MIN_EMPLOYERS = 15  # 15+ distinct employers chasing the same profile...
COMPETITIVE_RECENT_DAYS = 14  # ...counting postings from the last two weeks...
COMPETITIVE_RECENT_SHARE = 0.50  # ...and 50%+ of postings are that recent.

# --- Brief ------------------------------------------------------------------------------

BRIEF_TOP_SKILL_INSIGHTS = 3  # Skills that get an insight of their own.
LEAD_SKILLS_MIN, LEAD_SKILLS_MAX = 3, 6  # Skills to lead the job description with.
LEAD_SKILL_MIN_POSTINGS = 2  # A skill named in one posting is not worth leading an ad with.
MEMORY_PATH = ".cache/scout_memory.sqlite"  # Where the CLI keeps saved preferences.


class MissingConfigError(RuntimeError):
    """Raised at start-up so a missing key fails loudly before any API call is made."""


@dataclass(frozen=True)
class Settings:
    """Validated values from the environment; secrets are never logged or printed."""

    adzuna_app_id: str
    adzuna_app_key: str
    google_api_key: str
    groq_api_key: str | None
    llm_model: str
    batch_model: str
    fallback_model: str
    llm_max_concurrency: int
    max_api_calls_per_run: int


def load_env(environ: MutableMapping[str, str] = os.environ) -> None:
    """Fill the environment from `.env`, and from Streamlit secrets when deployed.

    Existing variables are never overwritten, so real environment settings win.
    """
    load_dotenv(override=False)
    try:
        from streamlit import runtime  # Imported lazily: the CLI and tests never need it.

        if not runtime.exists():
            return
        import streamlit as st

        for key, value in st.secrets.items():
            if isinstance(value, str):
                environ.setdefault(key, value)
    except Exception:
        # No Streamlit, or no secrets file: the .env values are all we have.
        return


def _optional_int(environ: Mapping[str, str], name: str, default: int) -> int:
    """Read a positive integer, treating an empty value as unset."""
    raw = (environ.get(name) or "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise MissingConfigError(f"{name} must be a whole number, got {raw!r}.") from exc
    if value < 1:
        raise MissingConfigError(f"{name} must be 1 or more, got {value}.")
    return value


def _optional_str(environ: Mapping[str, str], name: str) -> str | None:
    """Read a string, treating an empty value (as in .env.example) as unset."""
    return (environ.get(name) or "").strip() or None


def validate_env(environ: Mapping[str, str] = os.environ) -> Settings:
    """Check required keys and return typed settings.

    Takes the mapping as a parameter so tests can pass a dict instead of the real `.env`.
    """
    missing = [name for name in REQUIRED_ENV_VARS if not (environ.get(name) or "").strip()]
    if missing:
        raise MissingConfigError(
            f"Missing required environment variable(s): {', '.join(missing)}. "
            "Copy .env.example to .env and fill them in."
        )
    return Settings(
        adzuna_app_id=environ["ADZUNA_APP_ID"].strip(),
        adzuna_app_key=environ["ADZUNA_APP_KEY"].strip(),
        google_api_key=environ["GOOGLE_API_KEY"].strip(),
        groq_api_key=_optional_str(environ, "GROQ_API_KEY"),
        # Without a Groq key the main model is Gemini Flash-Lite, with no fallback.
        llm_model=_optional_str(environ, "LLM_MODEL")
        or (
            DEFAULT_LLM_MODEL if _optional_str(environ, "GROQ_API_KEY") else DEFAULT_FALLBACK_MODEL
        ),
        batch_model=_optional_str(environ, "BATCH_MODEL") or DEFAULT_BATCH_MODEL,
        fallback_model=_optional_str(environ, "FALLBACK_MODEL") or DEFAULT_FALLBACK_MODEL,
        llm_max_concurrency=_optional_int(
            environ, "LLM_MAX_CONCURRENCY", DEFAULT_LLM_MAX_CONCURRENCY
        ),
        max_api_calls_per_run=_optional_int(
            environ, "MAX_API_CALLS_PER_RUN", DEFAULT_MAX_API_CALLS_PER_RUN
        ),
    )
