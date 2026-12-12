"""Fakes shared by the graph tests: an LLM stand-in and a scripted tool-calling model."""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Iterator

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from scout import llm_calls
from scout.analysis.skills import keyword_skills
from scout.nodes.assess import from_rules, rule_findings
from scout.schemas import (
    BatchAnalysis,
    BriefDraft,
    ClarityAssessment,
    HiringRequest,
    PostingAnalysis,
    SearchPlan,
)

STOP = AIMessage(content="I have enough postings.")


class FakeLLM:
    """Stands in for llm_calls. Deterministic, and counts every call."""

    def __init__(self) -> None:
        self.calls: Counter[str] = Counter()
        self.batch_sizes: list[int] = []  # One entry per analyse_batch call.
        self._lock = threading.Lock()  # Batches run in parallel threads.
        self._active = 0
        self.max_parallel = 0  # Most analyse_batch calls seen running at once.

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
            elif question.field in ("location", "country"):
                updates["location"] = answer.strip()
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

    def analyse_batch(self, role: str, items: list[dict]) -> BatchAnalysis:
        """Every posting relevant, skills found by keyword, so results are predictable."""
        with self._lock:
            self.calls["analyse_batch"] += 1
            self.batch_sizes.append(len(items))
            self._active += 1
            self.max_parallel = max(self.max_parallel, self._active)
        try:
            threading.Event().wait(0.01)  # Long enough for parallel batches to overlap.
            return BatchAnalysis(
                results=[
                    PostingAnalysis(
                        posting_id=item["id"],
                        skills=keyword_skills(f"{item['title']} {item['description']}"),
                        relevant=True,
                    )
                    for item in items
                ]
            )
        finally:
            with self._lock:
                self._active -= 1

    def write_brief(self, facts: str, feedback: str | None = None) -> BriefDraft:
        """Wording with no numbers, so it always passes the number check."""
        self.calls["write_brief"] += 1
        return BriefDraft(
            summary="Demand for this role is steady. Pay data is limited.",
            job_title="Fake Title",
            lead_skills=[],
            outlook_reason="Based on the computed signals.",
        )


PATCHED = (
    "parse_request",
    "assess_clarity",
    "apply_answers",
    "make_plan",
    "search_step",
    "broader_titles",
    "analyse_batch",
    "write_brief",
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
