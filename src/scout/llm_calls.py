"""Every LLM call, as a small typed function. Nodes call these through the module
(`llm_calls.parse_request(...)`), so tests can patch them and never touch a model.

Each function raises if every model fails; the calling node then falls back to rules
and records the error.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool

from scout import prompts
from scout.config import MAX_DAYS_OLD, MIN_RELEVANT_POSTINGS, TARGET_POSTINGS
from scout.llm import structured_for, tool_model
from scout.schemas import (
    AppliedAnswers,
    BatchAnalysis,
    BriefDraft,
    BroaderTitles,
    ClarifyQuestion,
    ClarityAssessment,
    HiringRequest,
    PlanDraft,
    SearchPlan,
)


def _request_json(request: HiringRequest) -> str:
    return json.dumps(request.model_dump(), ensure_ascii=False)


def parse_request(text: str) -> HiringRequest:
    """Free text such as "Engineer, Texas" -> HiringRequest, unknown fields left null."""
    messages = [SystemMessage(prompts.PARSE_REQUEST), HumanMessage(f"Request: {text}")]
    return structured_for(HiringRequest).invoke(messages)


def assess_clarity(
    request: HiringRequest, rule_findings: list[str] | None = None
) -> ClarityAssessment:
    """Is the request clear? If not, 1-3 questions, each with a default."""
    findings = "\n".join(f"- {item}" for item in rule_findings or []) or "- none"
    messages = [
        SystemMessage(prompts.ASSESS_CLARITY),
        HumanMessage(f"Request: {_request_json(request)}\nRule checks found:\n{findings}"),
    ]
    return structured_for(ClarityAssessment).invoke(messages)


def apply_answers(
    request: HiringRequest,
    questions: list[ClarifyQuestion],
    answers: list[str],
    *,
    final_round: bool = False,
) -> tuple[HiringRequest, list[int]]:
    """Fold answers into the request. Returns (request, 1-based numbers of vague answers)."""
    lines = [
        f"{n}. Question: {q.question}\n   Default: {q.default}\n   Answer: {a!r}"
        for n, (q, a) in enumerate(zip(questions, answers, strict=True), start=1)
    ]
    messages = [
        SystemMessage(prompts.APPLY_ANSWERS),
        HumanMessage(
            f"Request: {_request_json(request)}\n"
            f"FINAL ROUND: {'yes' if final_round else 'no'}\n" + "\n".join(lines)
        ),
    ]
    result: AppliedAnswers = structured_for(AppliedAnswers).invoke(messages)
    valid = [n for n in result.vague_question_numbers if 1 <= n <= len(questions)]
    return result.request, sorted(set(valid))


def make_plan(request: HiringRequest) -> SearchPlan:
    """The LLM picks title variants and the search area; the numbers come from config,
    because thresholds are design decisions, not something to leave to a model."""
    messages = [
        SystemMessage(prompts.MAKE_PLAN),
        HumanMessage(f"Request: {_request_json(request)}"),
    ]
    draft: PlanDraft = structured_for(PlanDraft).invoke(messages)
    return plan_from(request, draft.title_variants, draft.where)


def plan_from(request: HiringRequest, titles: list[str], where: str | None) -> SearchPlan:
    """Build a SearchPlan from chosen titles and area. Shared with the rule fallback."""
    cleaned = list(dict.fromkeys(t.strip().lower() for t in titles if t and t.strip()))
    return SearchPlan(
        title_variants=cleaned[:6] or [(request.role or "").strip().lower()],
        where=(where or "").strip() or None,
        country_code=request.country_code or "",
        max_days_old=MAX_DAYS_OLD,
        target_postings=TARGET_POSTINGS,
        min_relevant=MIN_RELEVANT_POSTINGS,
        seniority=request.seniority,
        broaden_level=0,
        remote=request.work_mode == "remote",
    )


def search_step(
    system_prompt: str, messages: Sequence[AnyMessage], tools: Sequence[BaseTool]
) -> AIMessage:
    """One turn of the search agent: the model reads the plan and progress and either
    asks for tool calls or stops. The model, not our code, decides which calls to make."""
    reply = tool_model(tools).invoke([SystemMessage(system_prompt), *messages])
    if not isinstance(reply, AIMessage):
        raise TypeError(f"expected an AIMessage, got {type(reply).__name__}")
    return reply


def broader_titles(request: HiringRequest, current: list[str]) -> list[str]:
    """1-3 more general titles for the same role, for the first broadening retry."""
    messages = [
        SystemMessage(prompts.BROADER_TITLES),
        HumanMessage(f"Role: {request.role!r}\nCurrent titles: {json.dumps(current)}"),
    ]
    result: BroaderTitles = structured_for(BroaderTitles).invoke(messages)
    return result.titles


def analyse_batch(role: str, items: list[dict]) -> BatchAnalysis:
    """Skills and relevance for one batch. items carry only id, title and a short
    description, so the batch fits the small model's context."""
    messages = [
        SystemMessage(prompts.ANALYSE_BATCH),
        HumanMessage(f"Role: {role}\nPostings (JSON): {json.dumps(items, ensure_ascii=False)}"),
    ]
    return structured_for(BatchAnalysis, "batch").invoke(messages)


def write_brief(facts: str, feedback: str | None = None) -> BriefDraft:
    """The brief's wording from pre-computed facts. feedback names what was wrong with
    the last draft, so a retry can fix it instead of repeating it."""
    messages = [SystemMessage(prompts.WRITE_BRIEF), HumanMessage(facts)]
    if feedback:
        messages.append(
            HumanMessage(f"Your last draft was rejected: {feedback} Write it again, fixed.")
        )
    return structured_for(BriefDraft).invoke(messages)
