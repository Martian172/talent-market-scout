"""Terminal run with the pause/resume loop.

    python -m scout.cli "Engineer, Texas"
    python -m scout.cli "Engineer, Texas" --answers '[{"answers": ["software", "Austin"]}]'
    python -m scout.cli "Data Analyst, Bangalore" --auto-approve --out samples/run

Each run gets a fresh thread_id. When the graph pauses, the result carries
"__interrupt__"; we show the payload, collect answers, and resume with
Command(resume=...) on the same config, so the checkpointer restores the paused state.
"""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from langgraph.types import Command

from scout.config import MissingConfigError, load_env, validate_env
from scout.graph import build_graph

InputFn = Callable[[str], str]


def _ask(prompt: str, input_fn: InputFn) -> str | None:
    """Read one line; echo it when input is piped so the transcript shows it.
    Returns None when input has run out."""
    try:
        line = input_fn(prompt)
    except EOFError:
        print("(no input)")
        return None
    if input_fn is input and not sys.stdin.isatty():
        print(line)
    return line.strip()


def _answer_clarify(payload: dict, input_fn: InputFn) -> dict:
    print(f"\nThe agent needs a little more detail (round {payload.get('round', 1)}):")
    answers = []
    for number, question in enumerate(payload["questions"], start=1):
        default = payload.get("defaults", {}).get(question, "")
        print(f"  {number}. {question}")
        print(f"     (press Enter to use: {default})")
        line = _ask("     > ", input_fn)
        if not line:
            print(f"     using the default: {default}")
            line = default
        answers.append(line)
    return {"answers": answers}


def _answer_plan_review(payload: dict, input_fn: InputFn) -> dict:
    plan = payload["plan"]
    print("\nProposed search plan:")
    print(f"  titles:   {', '.join(plan['title_variants'])}")
    print(f"  where:    {plan.get('where') or 'whole country'} ({plan['country_code']})")
    print(f"  posted:   last {plan['max_days_old']} days")
    print(f"  target:   {plan['target_postings']} postings, need {plan['min_relevant']} relevant")
    choice = (_ask("Approve this plan? [Enter = approve, e = edit] ", input_fn) or "").lower()
    if not choice.startswith("e"):
        return {"action": "approve"}
    edits: dict[str, Any] = {}
    titles = _ask("  New titles, comma-separated (Enter keeps): ", input_fn)
    if titles:
        edits["title_variants"] = [t.strip() for t in titles.split(",") if t.strip()]
    where = _ask("  New location (Enter keeps, '-' for whole country): ", input_fn)
    if where:
        edits["where"] = None if where == "-" else where
    days = _ask("  Max days old (Enter keeps): ", input_fn)
    if days and days.isdigit():
        edits["max_days_old"] = int(days)
    return {"action": "edit", "plan": edits}


def respond(payload: Any, scripted: list[Any], input_fn: InputFn = input) -> Any:
    """The resume value for one pause: the next scripted answer, else ask the user."""
    if scripted:
        value = scripted.pop(0)
        print(f"\n[paused: {_kind(payload)}] scripted answer: {json.dumps(value)}")
        return value
    if _kind(payload) == "clarify":
        return _answer_clarify(payload, input_fn)
    if _kind(payload) == "plan_review":
        return _answer_plan_review(payload, input_fn)
    print(f"\nThe agent paused: {json.dumps(payload, default=str)}")
    return _ask("> ", input_fn) or ""


def _kind(payload: Any) -> str:
    return payload.get("kind", "unknown") if isinstance(payload, dict) else "unknown"


def _load_scripted(value: str | None) -> list[Any]:
    """--answers takes a JSON list (or a path to a JSON file): one item per pause."""
    if not value:
        return []
    path = Path(value)
    text = path.read_text(encoding="utf-8") if path.is_file() else value
    data = json.loads(text)
    return list(data) if isinstance(data, list) else [data]


def summarise(state: dict, thread_id: str) -> str:
    """The run's outcome as plain text."""
    lines = [f"\n=== Result (thread {thread_id}) ==="]
    request = state.get("request")
    if request is not None:
        lines.append(
            f"Request: role={request.role!r}, location={request.location!r}, "
            f"country={request.country_code!r}, currency={request.currency!r}, "
            f"seniority={request.seniority!r}"
        )
    qa_log = state.get("qa_log") or []
    if qa_log:
        lines.append("Questions and answers:")
        for qa in qa_log:
            tag = " (default applied)" if qa.used_default else ""
            lines.append(f"  [round {qa.round}] {qa.question} -> {qa.answer!r}{tag}")
    else:
        lines.append("Questions and answers: none, the request was clear.")
    plan = state.get("search_plan")
    if plan is not None:
        lines.append(
            f"Search plan: titles={plan.title_variants}, where={plan.where!r}, "
            f"country={plan.country_code}, last {plan.max_days_old} days, "
            f"target {plan.target_postings}, need {plan.min_relevant} relevant"
        )
    for title, items in (("Assumptions", "assumptions"), ("Errors", "errors")):
        values = state.get(items) or []
        lines.append(f"{title}:" + ("" if values else " none"))
        lines += [f"  - {value}" for value in values]
    return "\n".join(lines)


def _write_outputs(out: Path, state: dict, thread_id: str) -> None:
    """Save what exists so far; later phases add brief.json and brief.md here."""
    out.mkdir(parents=True, exist_ok=True)

    def dump(value: Any) -> Any:
        return value.model_dump(mode="json") if hasattr(value, "model_dump") else value

    record = {
        "thread_id": thread_id,
        "raw_request": state.get("raw_request"),
        "request": dump(state.get("request")),
        "qa_log": [dump(qa) for qa in state.get("qa_log") or []],
        "search_plan": dump(state.get("search_plan")),
        "assumptions": state.get("assumptions") or [],
        "errors": state.get("errors") or [],
    }
    (out / "run.json").write_text(json.dumps(record, indent=2, ensure_ascii=False), "utf-8")
    qa_lines = [f"# Questions asked\n\nRequest: {state.get('raw_request')}\n"]
    qa_lines += [
        f"- Round {qa.round}: {qa.question}\n  - Answer: {qa.answer}"
        + (" (default applied)" if qa.used_default else "")
        for qa in state.get("qa_log") or []
    ] or ["No questions: the request was clear."]
    (out / "questions.md").write_text("\n".join(qa_lines) + "\n", "utf-8")


def main(argv: list[str] | None = None, input_fn: InputFn = input) -> int:
    if hasattr(sys.stdout, "reconfigure"):  # Windows consoles default to cp1252.
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="python -m scout.cli", description=__doc__.split("\n")[0])
    parser.add_argument("request", help='Hiring request, e.g. "Data Analyst, Bangalore".')
    parser.add_argument("--answers", help="JSON list (or file) of resume values, one per pause.")
    parser.add_argument("--auto-approve", action="store_true", help="Skip the plan review.")
    parser.add_argument("--user-id", default="local", help="Key for saved preferences.")
    parser.add_argument("--out", type=Path, help="Folder to save run.json and questions.md.")
    args = parser.parse_args(argv)

    load_env()
    try:
        validate_env()
    except MissingConfigError as exc:
        print(f"Setup problem: {exc}")
        return 2
    try:
        scripted = _load_scripted(args.answers)
    except (OSError, ValueError) as exc:
        print(f"--answers must be a JSON list or a JSON file: {exc}")
        return 2

    graph = build_graph()
    thread_id = uuid.uuid4().hex
    config = {"configurable": {"thread_id": thread_id, "auto_approve_plan": args.auto_approve}}
    print(f"Request: {args.request}\nThread:  {thread_id}")

    result = graph.invoke({"raw_request": args.request, "user_id": args.user_id}, config)
    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        resume = respond(payload, scripted, input_fn)
        result = graph.invoke(Command(resume=resume), config)  # Same config, same thread.

    state = graph.get_state(config).values
    print(summarise(state, thread_id))
    if args.out:
        _write_outputs(args.out, state, thread_id)
        print(f"\nSaved run.json and questions.md to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
