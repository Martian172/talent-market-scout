"""Model factory: Gemini as the main model, Groq as the fallback, both on free tiers.

Reliability comes in three layers, cheapest first:
1. The provider client retries rate limits (HTTP 429) and server errors with backoff.
2. `with_retry` runs the whole structured call again, e.g. when the reply fails validation.
3. `with_fallbacks` switches to the Groq model if Gemini still fails.
The nodes add a fourth layer: if every model fails they fall back to simple rules and
record the error, so the run never crashes on an LLM failure.
"""

from __future__ import annotations

import warnings
from functools import lru_cache
from typing import Literal

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable
from pydantic import BaseModel

from scout.config import Settings, validate_env

ModelRole = Literal["main", "batch", "fallback"]

# Newer Gemini models fix their own sampling and warn that temperature=0 is ignored. The
# setting still matters for the Groq fallback, so keep it and silence only that warning.
warnings.filterwarnings("ignore", message=r".*uses fixed sampling defaults.*", category=UserWarning)

LLM_TIMEOUT_S = 60  # A structured reply rarely takes over 20 s; 60 s catches a hung call.
PROVIDER_MAX_RETRIES = 3  # Client-level retries with backoff on 429 and 5xx.
STRUCTURED_ATTEMPTS = 2  # Whole-call attempts per model before switching to the fallback.
# Wait between those attempts: about 1 s, growing, with jitter so parallel calls spread out.
RETRY_WAIT: dict[str, float] = {"initial": 1.0, "max": 10.0, "jitter": 1.0}


def _with_retry(runnable: Runnable) -> Runnable:
    return runnable.with_retry(
        stop_after_attempt=STRUCTURED_ATTEMPTS, exponential_jitter_params=RETRY_WAIT
    )


def _model_id(role: ModelRole, settings: Settings) -> str:
    return {
        "main": settings.llm_model,
        "batch": settings.batch_model,
        "fallback": settings.fallback_model,
    }[role]


@lru_cache(maxsize=8)
def _build(model_id: str) -> BaseChatModel:
    """One client per model id, reused across calls. Temperature 0: we want the same
    reading of the same request every time, not creativity."""
    return init_chat_model(
        model_id, temperature=0, timeout=LLM_TIMEOUT_S, max_retries=PROVIDER_MAX_RETRIES
    )


def get_model(role: ModelRole = "main", settings: Settings | None = None) -> BaseChatModel:
    """The chat model for a role: "main" for reasoning, "batch" for cheap bulk extraction,
    "fallback" for the other provider."""
    return _build(_model_id(role, settings or validate_env()))


def has_fallback(settings: Settings) -> bool:
    """Groq is optional: without its key the main model just gets its retries."""
    return bool(settings.groq_api_key)


def structured(
    model: BaseChatModel,
    schema: type[BaseModel],
    fallback: BaseChatModel | None = None,
) -> Runnable:
    """A runnable that returns a validated `schema` instance, never free text.

    A reply that fails Pydantic validation raises, which triggers the retry and then
    the fallback model.
    """
    chain = _with_retry(model.with_structured_output(schema))
    if fallback is None:
        return chain
    backup = _with_retry(fallback.with_structured_output(schema))
    return chain.with_fallbacks([backup])


def structured_for(
    schema: type[BaseModel], role: ModelRole = "main", settings: Settings | None = None
) -> Runnable:
    """`structured()` wired to the configured models, with Groq as fallback when set."""
    settings = settings or validate_env()
    fallback = get_model("fallback", settings) if has_fallback(settings) else None
    return structured(get_model(role, settings), schema, fallback)
