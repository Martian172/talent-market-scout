"""apply_answers: fold the user's answers into the request, or ask once more.

A vague answer ("not sure", blank) gets one follow-up round. In the final round every
vague answer is replaced by its question's default, and that choice is written to
`assumptions` and to the Q&A log so the brief can say what was assumed.
"""

from __future__ import annotations

import re

from scout import llm_calls
from scout.config import MAX_CLARIFY_ROUNDS
from scout.llm import describe_error
from scout.nodes.assess import _us_state_only
from scout.nodes.intake import (
    PREFERENCE_FIELDS,
    fill_country_and_currency,
    filled_fields,
    split_remote,
)
from scout.schemas import QA, ClarifyQuestion, ClarityAssessment, HiringRequest
from scout.state import ScoutState

# Answers that say nothing, whatever the question. The LLM catches subtler ones.
VAGUE_ANSWERS = {
    "",
    "any",
    "anything",
    "anywhere",
    "whatever",
    "not sure",
    "unsure",
    "dont know",
    "don t know",  # "don't know" after punctuation becomes a space.
    "i don t know",
    "do not know",
    "idk",
    "no idea",
    "dunno",
    "you choose",
    "you decide",
    "up to you",
    "no preference",
    "n a",
    "na",
    "none",
    "skip",
}


def is_vague(answer: str) -> bool:
    """True for empty or content-free answers, ignoring case and punctuation."""
    return re.sub(r"[^a-z0-9]+", " ", answer.casefold()).strip() in VAGUE_ANSWERS


_KEEP = re.compile(r"^\s*(?:keep|all\b|all of|the whole)", re.IGNORECASE)


def _rule_role(current: str | None, answer: str) -> str:
    """ "software" to "Which kind of engineer?" means "software engineer"; an answer that
    already names the job ("Software engineer") or is a new role is used as it is."""
    word = (current or "").strip()
    if word and len(word.split()) == 1 and word.casefold() not in answer.casefold():
        return f"{answer.strip()} {word.lower()}"
    return answer.strip()


def _rule_location(current: str | None, answer: str, field: str) -> str | None:
    if _KEEP.match(answer):
        return current  # "All of Texas", "Keep 'Lagos' as given".
    if field == "country" and current:
        return f"{current}, {answer.strip()}"  # "Which country is Lagos in?" "Nigeria".
    state_name = _us_state_only(current)
    if state_name and "," not in answer:
        return f"{answer.strip()}, {state_name}"  # "Austin" within Texas.
    return answer.strip()


def apply_by_rule(
    request: HiringRequest, questions: list[ClarifyQuestion], answers: list[str]
) -> HiringRequest:
    """Fold answers in without the LLM, by each question's field. Used only when the LLM
    fails, so the user's answers are not thrown away. Vague answers take the default."""
    values = request.model_dump()
    for question, answer in zip(questions, answers, strict=False):
        text = question.default if is_vague(answer) else answer
        if question.field == "role":
            values["role"] = _rule_role(values["role"], text)
        elif question.field in ("location", "country"):
            values["location"] = _rule_location(values["location"], text, question.field)
            values["country_code"] = None  # Mapped again from the new location.
        elif question.field in ("seniority", "currency", "work_mode"):
            candidate = {**values, question.field: text.strip().lower()}
            if question.field == "currency":
                candidate["currency"] = text.strip().upper()[:3]
            try:
                values = HiringRequest.model_validate(candidate).model_dump()
            except ValueError:
                continue  # An answer that does not fit the field is left out.
    return split_remote(HiringRequest.model_validate(values))


def apply_answers(state: ScoutState) -> dict:
    """Update the request from this round's answers; decide whether to ask again."""
    request = state["request"]
    questions = state["clarity"].questions
    round_number = state.get("clarify_rounds", 1)
    by_round = [qa.answer for qa in state.get("qa_log", []) if qa.round == round_number]
    answers = (by_round + [""] * len(questions))[: len(questions)]
    final_round = round_number >= MAX_CLARIFY_ROUNDS

    rule_vague = {n for n, answer in enumerate(answers, start=1) if is_vague(answer)}
    # In the final round, hand the model the default in place of a known-vague answer,
    # so the default is applied even if the model would not spot the vagueness.
    sent = [
        questions[n - 1].default if final_round and n in rule_vague else answer
        for n, answer in enumerate(answers, start=1)
    ]

    errors: list[str] = []
    assumptions: list[str] = []
    try:
        new_request, model_vague = llm_calls.apply_answers(
            request, questions, sent, final_round=final_round
        )
    except Exception as exc:
        errors.append(
            f"apply_answers: the LLM could not apply the answers ({describe_error(exc)}); "
            "applied them by rule, by each question's field."
        )
        new_request = apply_by_rule(request, questions, answers)
        # No second round without the model: vague answers take their defaults now.
        model_vague, final_round = [], True

    new_request = split_remote(new_request)
    if request.work_mode and new_request.work_mode is None:
        # An answer about the place does not cancel the remote request.
        new_request = new_request.model_copy(update={"work_mode": request.work_mode})
    vague = sorted(rule_vague | set(model_vague))
    answered = new_request  # Before the currency default below.
    new_request, filled = fill_country_and_currency(new_request)
    assumptions += filled

    if vague and not final_round:
        follow_up = [questions[n - 1] for n in vague]
        return {
            "request": new_request,
            "clarity": ClarityAssessment(
                is_clear=False,
                ambiguities=[f"Vague answer to: {q.question}" for q in follow_up],
                questions=follow_up,
            ),
            "assumptions": assumptions,
            "errors": errors,
        }

    # Fields the answers changed are now the user's, unless a default stood in for an
    # answer this round; a currency defaulted from the country stays the agent's guess.
    changed = [n for n in PREFERENCE_FIELDS if getattr(new_request, n) != getattr(request, n)]
    kept = [n for n in state.get("defaulted_fields", []) if n not in changed]
    guessed = changed if vague else []
    defaulted_fields = sorted(set(kept) | set(guessed) | set(filled_fields(answered, new_request)))

    defaults_used: list[QA] = []
    for n in vague:
        question = questions[n - 1]
        defaults_used.append(
            QA(
                question=question.question,
                answer=question.default,
                used_default=True,
                round=round_number,
            )
        )
        assumptions.append(
            f"Answer to '{question.question}' was vague ({answers[n - 1]!r}); "
            f"used the default: {question.default}."
        )
    return {
        "request": new_request,
        "defaulted_fields": defaulted_fields,
        "clarity": ClarityAssessment(is_clear=True),
        "qa_log": defaults_used,
        "assumptions": assumptions,
        "errors": errors,
    }
