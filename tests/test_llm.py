"""The structured-output chain: retry on a bad reply, then the fallback model."""

from __future__ import annotations

import time

import pytest
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, ValidationError

from scout import llm
from scout.config import Settings


@pytest.fixture(autouse=True)
def no_retry_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    """Real waits make sense against a rate-limited API, not in unit tests."""
    monkeypatch.setattr(llm, "RETRY_WAIT", {"initial": 0.0, "max": 0.0, "jitter": 0.0})


class Answer(BaseModel):
    value: int


class FakeModel:
    """Implements only what structured() uses: with_structured_output(schema)."""

    def __init__(self, replies: list) -> None:
        self.replies = replies
        self.calls = 0
        self.inputs: list = []  # The messages each call received.

    def with_structured_output(self, schema: type[BaseModel]) -> RunnableLambda:
        def reply(messages):
            self.calls += 1
            self.inputs.append(messages)
            item = self.replies[min(self.calls - 1, len(self.replies) - 1)]
            if isinstance(item, Exception):
                raise item
            return schema.model_validate(item)  # Raises on a malformed reply.

        return RunnableLambda(reply)


def test_valid_reply_is_returned_as_the_model() -> None:
    main = FakeModel([{"value": 3}])
    assert llm.structured(main, Answer).invoke("hi") == Answer(value=3)
    assert main.calls == 1


def test_malformed_reply_is_retried_once() -> None:
    main = FakeModel([{"value": "not a number"}, {"value": 5}])
    assert llm.structured(main, Answer).invoke("hi") == Answer(value=5)
    assert main.calls == 2


def test_fallback_model_used_after_retries_fail() -> None:
    main = FakeModel([RuntimeError("429 rate limited")])
    backup = FakeModel([{"value": 7}])
    assert llm.structured(main, Answer, backup).invoke("hi") == Answer(value=7)
    assert main.calls == llm.STRUCTURED_ATTEMPTS
    assert backup.calls == 1


def test_error_raised_when_every_model_fails() -> None:
    main = FakeModel([{"value": "bad"}])
    backup = FakeModel([{"value": "also bad"}])
    with pytest.raises(ValidationError):
        llm.structured(main, Answer, backup).invoke("hi")


def test_the_retry_is_told_what_was_wrong() -> None:
    main = FakeModel([{"value": "not a number"}, {"value": 5}])
    llm.structured(main, Answer).invoke("hi")
    first, second = main.inputs
    assert len(first) == 1  # Just the question.
    assert "Your last reply was invalid" in second[-1].content
    assert "value" in second[-1].content  # The field that failed is named.


def test_a_network_error_is_retried_without_feedback() -> None:
    main = FakeModel([RuntimeError("503 unavailable"), {"value": 4}])
    assert llm.structured(main, Answer).invoke("hi") == Answer(value=4)
    assert len(main.inputs[1]) == 1


@pytest.fixture
def clear_bench(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm, "_benched", {})


def test_a_quota_error_benches_the_main_model(clear_bench) -> None:
    quota = RuntimeError("429 RESOURCE_EXHAUSTED: You exceeded your current quota")
    main = FakeModel([quota])
    backup = FakeModel([{"value": 1}])
    chain = llm.structured(main, Answer, backup)
    assert chain.invoke("hi") == Answer(value=1)
    assert main.calls == 1  # Not retried: the daily quota will not come back in seconds.
    chain.invoke("again")
    assert main.calls == 1  # Benched: the second call went straight to the backup.
    assert backup.calls == 2


def test_the_bench_ends(clear_bench, monkeypatch: pytest.MonkeyPatch) -> None:
    main = FakeModel([RuntimeError("RESOURCE_EXHAUSTED"), {"value": 2}])
    llm.structured(main, Answer, FakeModel([{"value": 1}])).invoke("hi")
    monkeypatch.setattr(llm, "QUOTA_BENCH_S", 0)
    llm.bench(main)  # Re-bench with a zero-length bench: it is already over.
    assert llm.structured(main, Answer, FakeModel([{"value": 1}])).invoke("hi") == Answer(value=2)


class SlowModel:
    """Answers only after `delay` seconds, like an SDK stuck in its own retry loop."""

    def __init__(self, delay: float) -> None:
        self.delay = delay
        self.calls = 0

    def with_structured_output(self, schema: type[BaseModel]) -> RunnableLambda:
        def reply(_messages):
            self.calls += 1
            time.sleep(self.delay)
            return schema(value=9)

        return RunnableLambda(reply)


def test_a_call_past_the_deadline_moves_on_to_the_backup(
    clear_bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(llm, "CALL_DEADLINE_S", 0.05)
    slow, backup = SlowModel(delay=1.0), FakeModel([{"value": 1}])
    started = time.monotonic()
    assert llm.structured(slow, Answer, backup).invoke("hi") == Answer(value=1)
    assert time.monotonic() - started < 0.9  # Did not wait for the slow reply.
    assert slow.calls == 1  # Not retried: a second wait would double the delay.
    assert llm.is_benched(slow)


def test_a_slow_call_without_a_backup_raises_a_deadline_error(
    clear_bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(llm, "CALL_DEADLINE_S", 0.05)
    with pytest.raises(llm.CallDeadlineExceeded):
        llm.structured(SlowModel(delay=1.0), Answer).invoke("hi")


def _settings(groq: str | None) -> Settings:
    return Settings(
        adzuna_app_id="a",
        adzuna_app_key="b",
        google_api_key="c",
        groq_api_key=groq,
        llm_model="google_genai:main-model",
        batch_model="google_genai:batch-model",
        fallback_model="groq:fallback-model",
        llm_max_concurrency=2,
        max_api_calls_per_run=20,
    )


def test_groq_backups_only_when_groq_key_is_set() -> None:
    with_groq = llm.backup_ids("main", _settings("key"))
    assert "groq:fallback-model" in with_groq
    without = llm.backup_ids("main", _settings(None))
    assert without == ["google_genai:batch-model"]  # Only the other Gemini model.
    assert not any(model_id.startswith("groq:") for model_id in without)


def test_model_ids_follow_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[str] = []
    monkeypatch.setattr(llm, "_build", lambda model_id: built.append(model_id) or model_id)
    settings = _settings("key")
    assert llm.get_model("main", settings) == "google_genai:main-model"
    assert llm.get_model("batch", settings) == "google_genai:batch-model"
    assert llm.get_model("fallback", settings) == "groq:fallback-model"


def test_clients_leave_retries_to_our_own_layer(
    monkeypatch: pytest.MonkeyPatch, real_build
) -> None:
    """A spent daily quota must reach the Groq switch at once, not after the client has
    waited out the server's "retry later" (about 30 s on Gemini) for nothing."""
    seen: list[dict] = []
    monkeypatch.setattr(llm, "init_chat_model", lambda model_id, **kw: seen.append(kw) or kw)
    real_build("google_genai:any-model")
    assert seen[0]["max_retries"] == 0
    assert seen[0]["timeout"] == llm.LLM_TIMEOUT_S


def test_the_backup_is_never_the_same_model(monkeypatch: pytest.MonkeyPatch) -> None:
    """Groq main, Flash-Lite fallback: the batch model is Flash-Lite too, so its backup
    must be Groq, not a second try of the model that just failed."""
    settings = Settings(
        adzuna_app_id="a",
        adzuna_app_key="b",
        google_api_key="c",
        groq_api_key="q",
        llm_model="groq:main",
        batch_model="google_genai:lite",
        fallback_model="google_genai:lite",
        llm_max_concurrency=2,
        max_api_calls_per_run=20,
    )
    spare = "groq:openai/gpt-oss-20b"  # Same speed, its own daily quota.
    assert llm.backup_ids("main", settings) == [spare, "google_genai:lite"]
    assert llm.backup_ids("agent", settings) == [spare, "google_genai:lite"]
    assert llm.backup_ids("batch", settings) == ["groq:main", spare]
    for role in ("main", "agent", "batch"):
        ids = llm.backup_ids(role, settings)
        assert llm._model_id(role, settings) not in ids
        assert len(ids) == len(set(ids))


def test_no_groq_backup_when_its_key_is_missing() -> None:
    settings = _settings(None)  # Gemini main, Groq fallback, no Groq key.
    assert llm.backup_ids("main", settings) == ["google_genai:batch-model"]
    assert llm.backup_ids("batch", settings) == ["google_genai:main-model"]


def test_groq_rate_limit_counts_as_spent_quota() -> None:
    groq = RuntimeError(
        "Error code: 429 - Rate limit reached for model `openai/gpt-oss-120b` on "
        "requests per day (RPD): Limit 100, Used 100. code: rate_limit_exceeded"
    )
    assert llm.is_quota_error(groq)
    assert not llm.is_quota_error(RuntimeError("503 Service Unavailable"))


def test_the_chain_moves_past_every_spent_model(clear_bench) -> None:
    """Groq 120b and the spare are both out of quota: the third model answers, and the
    next call skips the two benched ones without trying them."""
    spent = RuntimeError("429 rate_limit_exceeded")
    first, second = FakeModel([spent]), FakeModel([spent])
    third = FakeModel([{"value": 9}])
    chain = llm.structured(first, Answer, second, more=[third])
    assert chain.invoke("hi") == Answer(value=9)
    chain.invoke("again")
    assert (first.calls, second.calls, third.calls) == (1, 1, 2)


def test_a_failed_chain_names_every_model_tried(clear_bench) -> None:
    spent = RuntimeError("429 rate_limit_exceeded")
    first, second = FakeModel([spent]), FakeModel([ConnectionError("down")])
    with pytest.raises(ConnectionError) as caught:
        llm.structured(first, Answer, second).invoke("hi")
    text = llm.describe_error(caught.value)
    assert text.startswith("ConnectionError; tried ")
    assert "(RuntimeError)" in text and "(ConnectionError)" in text


def test_a_single_model_error_is_just_its_type() -> None:
    assert llm.describe_error(ValueError("x")) == "ValueError"
