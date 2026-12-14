"""Model factory: Groq as the main model, Gemini Flash-Lite as the fallback, both free.

Reliability comes in two layers, cheapest first:
1. The whole structured call runs once more after a network or server error (with
   backoff), or after a reply that failed validation; that retry is told what was
   wrong, so the model can fix it instead of repeating it.
2. A different model takes over if the first still fails. After a quota error or a
   hang that model is benched for a while, so later calls skip it instead of waiting.
Every attempt also has a hard wall-clock deadline: a provider SDK can sit in its own
retry loop (honouring a server's "retry later") well past the HTTP timeout, so a model
that has not answered in time is treated as failed and, briefly, benched.
The nodes add a third layer: if every model fails they fall back to simple rules and
record the error, so the run never crashes on an LLM failure.
"""

from __future__ import annotations

import contextvars
import logging
import random
import time
import warnings
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from functools import lru_cache
from typing import Literal

from langchain.chat_models import init_chat_model
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.tools import BaseTool
from pydantic import BaseModel, ValidationError

from scout.config import Settings, validate_env

ModelRole = Literal["main", "agent", "batch", "fallback"]

# Newer Gemini models fix their own sampling and warn that temperature=0 is ignored. The
# setting still matters for Groq, so keep it and silence only that warning.
warnings.filterwarnings("ignore", message=r".*uses fixed sampling defaults.*", category=UserWarning)
# After a turn answered by Groq, Gemini's adapter logs a warning per message
# that it drops Groq's reasoning text. That is correct and harmless; keep real errors.
logging.getLogger("langchain_google_genai").setLevel(logging.ERROR)

LLM_TIMEOUT_S = 20  # A structured reply rarely takes over 10 s; 20 s catches a hung call.
# The provider clients do not retry on their own. On a 429 the Google client waits out the
# server's "retry later" (about 30 s), only to fail again when the daily quota is spent;
# our own layer retries other errors with backoff and sends a quota error straight to
# the backup model.
PROVIDER_MAX_RETRIES = 0
STRUCTURED_ATTEMPTS = 2  # Whole-call attempts per model before switching to the fallback.
QUOTA_BENCH_S = 600  # After a daily-quota error, skip that model for 10 minutes.
CALL_DEADLINE_S = 25  # Hard cap per attempt, whatever the SDK does inside the call.
# After a call misses the deadline, skip that model for 10 minutes: a model that hung once
# usually hangs again, and each hang costs a whole deadline.
SLOW_BENCH_S = 600
# Error text that means "no more requests today": retrying cannot help.
_QUOTA_MARKERS = ("RESOURCE_EXHAUSTED", "exceeded your current quota", "quota exceeded")
# Wait between those attempts: about 1 s, growing, with jitter so parallel calls spread out.
RETRY_WAIT: dict[str, float] = {"initial": 1.0, "max": 10.0, "jitter": 1.0}


# Models benched after a quota error: id(model) -> monotonic time the bench ends.
_benched: dict[int, float] = {}


def is_quota_error(exc: BaseException) -> bool:
    text = str(exc)
    return any(marker.casefold() in text.casefold() for marker in _QUOTA_MARKERS)


# Runs each model call so the caller can stop waiting at the deadline. A call that
# misses it keeps running in its thread until the SDK gives up; its result is ignored.
_CALLS = ThreadPoolExecutor(max_workers=8, thread_name_prefix="llm-call")


class CallDeadlineExceeded(TimeoutError):
    """The model did not answer within CALL_DEADLINE_S."""


def bench(model: object, seconds: float | None = None) -> None:
    _benched[id(model)] = time.monotonic() + (QUOTA_BENCH_S if seconds is None else seconds)


def invoke_by_deadline(runnable: Runnable, messages: list[BaseMessage]) -> object:
    """runnable.invoke(messages), but give up after CALL_DEADLINE_S. The context is
    copied so the call keeps LangGraph's run context in its worker thread."""
    future = _CALLS.submit(contextvars.copy_context().run, runnable.invoke, messages)
    try:
        return future.result(timeout=CALL_DEADLINE_S)
    except FutureTimeout:
        future.cancel()
        raise CallDeadlineExceeded(f"no reply within {CALL_DEADLINE_S} s") from None


def is_benched(model: object) -> bool:
    return _benched.get(id(model), 0.0) > time.monotonic()


def _wait(attempt: int) -> None:
    delay = min(RETRY_WAIT["initial"] * 2**attempt, RETRY_WAIT["max"])
    time.sleep(delay + random.uniform(0, RETRY_WAIT["jitter"]))


def _as_messages(value: object) -> list[BaseMessage]:
    if isinstance(value, str):
        return [HumanMessage(value)]
    return list(value)  # type: ignore[arg-type]


def _feedback(exc: Exception) -> HumanMessage:
    """Tell the model what was wrong with its last reply, briefly."""
    detail = " ".join(str(exc).split())[:600]
    return HumanMessage(
        f"Your last reply was invalid: {detail} Reply again with output that fits the "
        "schema exactly."
    )


def _attempts(runnable: Runnable, messages: list[BaseMessage]) -> object:
    """STRUCTURED_ATTEMPTS tries on one model. A validation failure is fed back into the
    next try. A quota error or a missed deadline is not retried on the same model: the
    quota will not come back in seconds, and a second wait would double the delay."""
    current = messages
    last: Exception | None = None
    for attempt in range(STRUCTURED_ATTEMPTS):
        if attempt:
            _wait(attempt - 1)
        try:
            return invoke_by_deadline(runnable, current)
        except (ValidationError, OutputParserException) as exc:
            last = exc
            current = [*messages, _feedback(exc)]
        except Exception as exc:
            last = exc
            if is_quota_error(exc) or isinstance(exc, CallDeadlineExceeded):
                break
    assert last is not None
    raise last


def _guarded(main_model: object, main: Runnable, backup: Runnable | None, run) -> Runnable:
    """Main model first (unless benched), then the backup. run(runnable, messages) makes
    the actual attempts, so structured calls and tool calls share the same switching."""

    def invoke(value: object) -> object:
        messages = _as_messages(value)
        if backup is None or not is_benched(main_model):
            try:
                return run(main, messages)
            except Exception as exc:
                if is_quota_error(exc):
                    bench(main_model)
                elif isinstance(exc, CallDeadlineExceeded):
                    bench(main_model, SLOW_BENCH_S)
                if backup is None:
                    raise
        return run(backup, messages)

    return RunnableLambda(invoke)


def _model_id(role: ModelRole, settings: Settings) -> str:
    return {
        "main": settings.llm_model,
        "agent": settings.llm_model,  # Tool calling needs the stronger model.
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
    """The chat model for a role: "main" for reasoning, "agent" for tool calling, "batch"
    for cheap bulk extraction, "fallback" for the other provider."""
    return _build(_model_id(role, settings or validate_env()))


def _has_key(model_id: str, settings: Settings) -> bool:
    if model_id.startswith("groq:"):
        return bool(settings.groq_api_key)
    return bool(settings.google_api_key)


def backup_id(role: ModelRole, settings: Settings) -> str | None:
    """The model that takes over for `role`: the fallback, or the main model when the
    role already uses the fallback (the batch model is Flash-Lite too). Never the same
    model again, and only one whose provider key is set."""
    primary = _model_id(role, settings)
    for candidate in (settings.fallback_model, settings.llm_model):
        if candidate != primary and _has_key(candidate, settings):
            return candidate
    return None


def has_fallback(settings: Settings) -> bool:
    """Whether the main model has another model to switch to."""
    return backup_id("main", settings) is not None


def structured(
    model: BaseChatModel,
    schema: type[BaseModel],
    fallback: BaseChatModel | None = None,
) -> Runnable:
    """A runnable that returns a validated `schema` instance, never free text.

    A reply that fails Pydantic validation is retried with the error fed back, then
    the fallback model gets the same treatment.
    """
    main = model.with_structured_output(schema)
    backup = fallback.with_structured_output(schema) if fallback is not None else None
    return _guarded(model, main, backup, _attempts)


def structured_for(
    schema: type[BaseModel], role: ModelRole = "main", settings: Settings | None = None
) -> Runnable:
    """`structured()` wired to the configured models, with a different model as backup."""
    settings = settings or validate_env()
    backup = backup_id(role, settings)
    return structured(get_model(role, settings), schema, _build(backup) if backup else None)


def tool_model(tools: Sequence[BaseTool], settings: Settings | None = None) -> Runnable:
    """The agent model with `tools` bound, so it can decide which calls to make.

    If the main model fails or is benched, the backup model with the same tools takes over.
    """
    settings = settings or validate_env()
    model = get_model("agent", settings)
    other = backup_id("agent", settings)
    backup = _build(other).bind_tools(tools) if other else None
    return _guarded(model, model.bind_tools(tools), backup, invoke_by_deadline)
