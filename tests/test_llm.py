"""The structured-output chain: retry on a bad reply, then the fallback model."""

from __future__ import annotations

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

    def with_structured_output(self, schema: type[BaseModel]) -> RunnableLambda:
        def reply(_messages):
            self.calls += 1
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


def test_fallback_only_when_groq_key_is_set() -> None:
    assert llm.has_fallback(_settings("key")) is True
    assert llm.has_fallback(_settings(None)) is False


def test_model_ids_follow_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[str] = []
    monkeypatch.setattr(llm, "_build", lambda model_id: built.append(model_id) or model_id)
    settings = _settings("key")
    assert llm.get_model("main", settings) == "google_genai:main-model"
    assert llm.get_model("batch", settings) == "google_genai:batch-model"
    assert llm.get_model("fallback", settings) == "groq:fallback-model"
