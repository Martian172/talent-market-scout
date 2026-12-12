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
DEFAULT_LLM_MODEL = "google_genai:gemini-3.8-flash"
DEFAULT_BATCH_MODEL = "google_genai:gemini-3.5-flash-lite"
DEFAULT_FALLBACK_MODEL = "groq:openai/gpt-oss-120b"
DEFAULT_LLM_MAX_CONCURRENCY = 2  # Gemini free tier has low per-minute limits.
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
OUTLIER_IQR_FACTOR = 1.5  # Tukey's rule: drop salaries outside 1.5 x IQR.

# --- Confidence tags (High / Medium / Low) ---------------------------------------------

HIGH_MIN_POSTINGS = 30  # High needs at least this many supporting postings...
HIGH_MIN_SKILL_SHARE = 0.40  # ...and, for skills, the skill appears in 40%+ of them...
HIGH_MIN_DISCLOSED_SALARIES = 20  # ...and, for pay, 20+ disclosed, non-predicted salaries...
HIGH_MAX_IQR_SPREAD = 0.50  # ...with a P25-P75 spread under 50% of the median.
MEDIUM_MIN_POSTINGS = 10  # 10-29 postings (or 30+ with a mixed signal) is Medium.

# --- Hiring outlook (demand signals used as proxies for supply) ------------------------

HARD_STALE_DAYS = 30  # A posting older than this counts as a role staying open.
HARD_STALE_SHARE = 0.40  # 40%+ stale postings means the role is Hard to fill.
NICHE_MAX_POSTINGS = 15  # Fewer postings than this marks a niche role...
NICHE_MIN_SPECIALIST_SKILLS = 3  # ...and asking for 3+ specialist skills makes it Hard to fill.
HARD_PAY_PREMIUM_RATIO = 1.20  # Median pay 20%+ above the broadened search's median.
COMPETITIVE_MIN_EMPLOYERS = 15  # 15+ distinct employers chasing the same profile...
COMPETITIVE_RECENT_DAYS = 14  # ...counting postings from the last two weeks...
COMPETITIVE_RECENT_SHARE = 0.50  # ...and 50%+ of postings are that recent.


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
        llm_model=_optional_str(environ, "LLM_MODEL") or DEFAULT_LLM_MODEL,
        batch_model=_optional_str(environ, "BATCH_MODEL") or DEFAULT_BATCH_MODEL,
        fallback_model=_optional_str(environ, "FALLBACK_MODEL") or DEFAULT_FALLBACK_MODEL,
        llm_max_concurrency=_optional_int(
            environ, "LLM_MAX_CONCURRENCY", DEFAULT_LLM_MAX_CONCURRENCY
        ),
        max_api_calls_per_run=_optional_int(
            environ, "MAX_API_CALLS_PER_RUN", DEFAULT_MAX_API_CALLS_PER_RUN
        ),
    )
