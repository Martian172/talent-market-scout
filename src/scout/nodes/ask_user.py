"""ask_user: the human-in-the-loop pause. It does nothing but ask and record.

When the run resumes, LangGraph re-runs this node from its first line, so everything
before `interrupt()` runs twice. That is why this node only reads state to build the
payload (cheap and repeatable), and why every LLM call lives in `assess` before it and
`apply_answers` after it. `interrupt()` is not wrapped in try/except, because it pauses
by raising an exception that must reach LangGraph.
"""

from __future__ import annotations

from typing import Any

from langgraph.types import interrupt

from scout.schemas import QA, ClarifyQuestion
from scout.state import ScoutState


def answers_from(resume: Any, questions: list[ClarifyQuestion]) -> list[str]:
    """Read the resume value into one answer per question, in order.

    Accepts {"answers": [...]} (by position), {"answers": {question or "1": answer}}, or a
    bare list/dict. A missing answer becomes "", which apply_answers treats as vague.
    """
    raw = resume.get("answers", resume) if isinstance(resume, dict) else resume
    if isinstance(raw, str):
        raw = [raw]
    if isinstance(raw, list):
        values = [raw[i] if i < len(raw) else "" for i in range(len(questions))]
    elif isinstance(raw, dict):
        values = [
            raw.get(q.question, raw.get(str(i), raw.get(i, "")))
            for i, q in enumerate(questions, start=1)
        ]
    else:
        values = [""] * len(questions)
    return ["" if v is None else str(v).strip() for v in values]


def ask_user(state: ScoutState) -> dict:
    """Pause with the questions; on resume, record the answers for this round."""
    questions = state["clarity"].questions
    round_number = state.get("clarify_rounds", 0) + 1
    resume = interrupt(
        {
            "kind": "clarify",
            "round": round_number,
            "questions": [q.question for q in questions],
            "defaults": {q.question: q.default for q in questions},
        }
    )
    answers = answers_from(resume, questions)
    return {
        "qa_log": [
            QA(question=q.question, answer=a, round=round_number)
            for q, a in zip(questions, answers, strict=True)
        ],
        "clarify_rounds": round_number,
    }
