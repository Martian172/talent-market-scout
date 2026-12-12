"""Fakes shared by the graph tests: an LLM stand-in and a scripted tool-calling model."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from scout import llm_calls
from scout.nodes.assess import from_rules, rule_findings
from scout.schemas import ClarityAssessment, HiringRequest, SearchPlan

STOP = AIMessage(content="I have enough postings.")


class FakeLLM:
    """Stands in for llm_calls. Deterministic, and counts every call."""

    def __init__(self) -> None:
        self.calls: Counter[str] = Counter()

    def parse_request(self, text: str) -> HiringRequest:
        self.calls["parse_request"] += 1
        role, _, location = text.partition(",")
        return HiringRequest(role=role.strip() or None, location=location.strip() or None)

    def assess_clarity(self, request: HiringRequest, findings=None) -> ClarityAssessment:
        self.calls["assess_clarity"] += 1
        return from_rules(rule_findings(request))

    def apply_answers(self, request, questions, answers, *, final_round=False):
        self.calls["apply_answers"] += 1
        updates, vague = {}, []
        for number, (question, answer) in enumerate(zip(questions, answers, strict=True), start=1):
            if answer.strip().lower() in {"", "not sure", "no idea"}:
                vague.append(number)
                answer = question.default if final_round else ""
            if not answer:
                continue
            if question.question.startswith("Which kind of"):
                updates["role"] = answer if " " in answer else f"{answer.title()} Engineer"
            elif question.question.startswith("All of"):
                updates["location"] = answer.removeprefix("All of ").strip()
        return request.model_copy(update=updates), vague

    def make_plan(self, request: HiringRequest) -> SearchPlan:
        self.calls["make_plan"] += 1
        return llm_calls.plan_from(request, [request.role or ""], request.location)

    def search_step(self, system_prompt, messages, tools) -> AIMessage:
        """By default the agent stops at once; fetch tests script it instead."""
        self.calls["search_step"] += 1
        return STOP

    def broader_titles(self, request: HiringRequest, current: list[str]) -> list[str]:
        self.calls["broader_titles"] += 1
        return [f"{current[0]} associate"] if current else []


PATCHED = (
    "parse_request",
    "assess_clarity",
    "apply_answers",
    "make_plan",
    "search_step",
    "broader_titles",
)


class CountingIterator(Iterator[AIMessage]):
    """Feeds scripted replies to the fake model and counts how many were used."""

    def __init__(self, replies: list[AIMessage]) -> None:
        self.replies = list(replies)
        self.used = 0

    def __next__(self) -> AIMessage:
        if self.used >= len(self.replies):
            return STOP  # Out of script: stop searching rather than crash the test.
        self.used += 1
        return self.replies[self.used - 1]


class FakeToolModel(GenericFakeChatModel):
    """A tool-calling chat model that replays scripted AIMessages.

    bind_tools returns self, so the code under test binds tools exactly as it would to a
    real model, and the scripted replies carry the tool calls.
    """

    def bind_tools(self, tools, **kwargs):  # noqa: ANN001, ARG002
        return self


def tool_call(title: str, page: int = 1, call_id: str | None = None) -> dict:
    return {
        "name": "search_jobs",
        "args": {"title": title, "page": page},
        "id": call_id or f"call-{title}-{page}",
        "type": "tool_call",
    }
