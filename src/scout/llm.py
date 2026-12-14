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
# Error text that means the model's quota is spent (Gemini's daily quota, Groq's
# requests or tokens per day or minute): retrying the same model cannot help soon.
_QUOTA_MARKERS = (
    "RESOURCE_EXHAUSTED",
    "exceeded your current quota",
    "quota exceeded",
    "rate_limit_exceeded",
    "Rate limit reached",
)
# Each Groq model has its own small free daily quota (100 requests for gpt-oss-120b), so
# a second Groq model is the first stand-in for the first: same speed, separate quota.
SPARE_MODELS: tuple[str, ...] = ("groq:openai/gpt-oss-20b",)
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


def _guarded(chain: Sequence[tuple[object, Runnable]], run) -> Runnable:
    """Each (model, runnable) in order until one answers, skipping benched models; if
    every model is benched, all are tried anyway. run(runnable, messages) makes the
    attempts, so structured calls and tool calls share the same switching."""

    def invoke(value: object) -> object:
        messages = _as_messages(value)
        ready = [link for link in chain if not is_benched(link[0])] or list(chain)
        last: Exception | None = None
        tried: list[str] = []
        for model, runnable in ready:
            try:
                return run(runnable, messages)
            except Exception as exc:
                last = exc
                tried.append(f"{_model_name(model)} ({type(exc).__name__})")
                if is_quota_error(exc):
                    bench(model)
                elif isinstance(exc, CallDeadlineExceeded):
                    bench(model, SLOW_BENCH_S)
        assert last is not None
        if len(ready) > 1:
            _note_tries(last, tried)
        raise last

    return RunnableLambda(invoke)


def _model_name(model: object) -> str:
    return str(getattr(model, "model_name", None) or getattr(model, "model", None) or "model")


def _note_tries(exc: Exception, tried: list[str]) -> None:
    """Record every model tried on the exception that is raised, so the run notes can
    say which models failed and how, not just the type of the last error."""
    try:
        exc.add_note("tried " + ", ".join(tried))
    except Exception:  # Some extension exception types do not accept notes.
        pass


def describe_error(exc: BaseException) -> str:
    """The error's type, plus the models tried when a whole chain failed. Used in the
    run notes, so a reader can tell a spent quota from an outage."""
    notes = [n for n in getattr(exc, "__notes__", None) or [] if n.startswith("tried ")]
    return f"{type(exc).__name__}; {notes[-1]}" if notes else type(exc).__name__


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


def backup_ids(role: ModelRole, settings: Settings) -> list[str]:
    """The models that take over for `role`, in order. A Groq primary is backed first by
    the spare Groq model (a separate quota), then the fallback and the other configured
    models. Never the primary again, each model once, only those whose key is set."""
    primary = _model_id(role, settings)
    spare = list(SPARE_MODELS) if primary.startswith("groq:") else []
    candidates = [
        *spare,
        settings.fallback_model,
        settings.llm_model,
        settings.batch_model,
        *SPARE_MODELS,
    ]
    chosen: list[str] = []
    for candidate in candidates:
        if candidate != primary and candidate not in chosen and _has_key(candidate, settings):
            chosen.append(candidate)
    return chosen


def backup_id(role: ModelRole, settings: Settings) -> str | None:
    """The first model that takes over for `role`, if any."""
    ids = backup_ids(role, settings)
    return ids[0] if ids else None


def has_fallback(settings: Settings) -> bool:
    """Whether the main model has another model to switch to."""
    return backup_id("main", settings) is not None


def structured(
    model: BaseChatModel,
    schema: type[BaseModel],
    fallback: BaseChatModel | None = None,
    *,
    more: Sequence[BaseChatModel] = (),
) -> Runnable:
    """A runnable that returns a validated `schema` instance, never free text.

    A reply that fails Pydantic validation is retried with the error fed back, then
    the fallback model, and any `more` after it, get the same treatment.
    """
    models = [model, *([fallback] if fallback is not None else []), *more]
    return _guarded([(m, m.with_structured_output(schema)) for m in models], _attempts)


def structured_for(
    schema: type[BaseModel], role: ModelRole = "main", settings: Settings | None = None
) -> Runnable:
    """`structured()` wired to the configured models, with the backups in order."""
    settings = settings or validate_env()
    backups = [_build(model_id) for model_id in backup_ids(role, settings)]
    first = backups[0] if backups else None
    return structured(get_model(role, settings), schema, first, more=backups[1:])


def tool_model(tools: Sequence[BaseTool], settings: Settings | None = None) -> Runnable:
    """The agent model with `tools` bound, so it can decide which calls to make.

    If the main model fails or is benched, the backups with the same tools take over.
    """
    settings = settings or validate_env()
    models = [get_model("agent", settings), *map(_build, backup_ids("agent", settings))]
    return _guarded([(m, m.bind_tools(tools)) for m in models], invoke_by_deadline)
