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
import sqlite3
import sys
import uuid
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage
from langgraph.store.sqlite import SqliteStore
from langgraph.types import Command

from scout.config import MEMORY_PATH, MissingConfigError, Settings, load_env, validate_env
from scout.graph import build_graph
from scout.nodes.save_memory import PREFERENCES_KEY, namespace
from scout.render import to_markdown
from scout.schemas import MarketStats
from scout.tools.adzuna import AdzunaClient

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


def keyword_answers(script: list[tuple[str, str]], log: list[str] | None = None):
    """A resume function for run_request that answers without a person: each clarify
    question gets the answer of the first keyword found in it (the LLM words the
    questions, so exact matching would be fragile), or "" to take its default. A plan
    review is approved. Used by scripts/smoke.py and scripts/make_samples.py."""

    def answer(payload: Any) -> Any:
        if _kind(payload) == "clarify":
            answers = []
            for question in payload["questions"]:
                reply = next((a for key, a in script if key in question.casefold()), "")
                if log is not None:
                    log.append(f"Q: {question} -> {reply or '(default)'}")
                answers.append(reply)
            return {"answers": answers}
        if _kind(payload) == "plan_review":
            return {"action": "approve"}
        return ""

    return answer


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


def run_until_pause(graph: Any, value: Any, config: dict, *, show: bool = True) -> tuple:
    """Run (or resume) the graph, printing each step; return pending interrupts, if any."""
    pending: tuple = ()
    for chunk in graph.stream(value, config, stream_mode="updates"):
        for node, update in chunk.items():
            if node == "__interrupt__":
                pending = update
            elif show:
                trace(node, update or {})
    return pending


@dataclass
class RunResult:
    """What one request produced: the final state and the pauses it went through."""

    state: dict
    pauses: list[str] = field(default_factory=list)  # Kinds, e.g. ["clarify"].


def run_request(
    graph: Any,
    request: str,
    config: dict,
    answer: Callable[[Any], Any],
    *,
    user_id: str = "local",
    show: bool = True,
) -> RunResult:
    """Run one request to the end on one thread, resuming each pause with answer(payload).
    Shared by the CLI and scripts/smoke.py, so both drive the graph the same way."""
    pauses: list[str] = []
    pending = run_until_pause(
        graph, {"raw_request": request, "user_id": user_id}, config, show=show
    )
    while pending:
        payload = pending[0].value
        pauses.append(_kind(payload))
        resume = answer(payload)
        pending = run_until_pause(graph, Command(resume=resume), config, show=show)
    return RunResult(state=graph.get_state(config).values, pauses=pauses)


def trace(node: str, update: dict) -> None:
    """One line per step, so a run shows the tool calls the model chose and the counts."""
    if node == "search_agent":
        replies = [m for m in update.get("messages", []) if isinstance(m, AIMessage)]
        for reply in replies:
            if reply.tool_calls:
                calls = ", ".join(
                    f"search_jobs(title={c['args'].get('title')!r}, page={c['args'].get('page')})"
                    for c in reply.tool_calls
                )
                count = len(reply.tool_calls)
                print(f"[search_agent] {_model(reply)} chose {count} call(s): {calls}")
            else:
                print(f"[search_agent] {_model(reply)} stopped: {_text(reply)[:120]}")
        if not replies:
            print("[search_agent] stopped by code: target met, budget used or stop error")
    elif node == "tools":
        for message in update.get("messages", []):
            print(f"[tools] {_text(message)[:150]}")
    elif node == "collect":
        print(
            f"[collect] kept {len(update.get('postings', []))} relevant this batch "
            f"(before dedupe); fetched so far {update.get('fetched_count', 0)}; "
            f"tool calls so far {update.get('api_calls', 0)}"
        )
    elif node == "coverage":
        verdict = "enough" if update.get("coverage_ok") else "too few"
        print(f"[coverage] {verdict} relevant postings")
    elif node == "analyse_batch":
        for batch in update.get("batch_results", []):
            kept = sum(1 for r in batch.results if r.relevant)
            with_skills = sum(1 for r in batch.results if r.skills)
            print(
                f"[analyse_batch] read {len(batch.results)} postings: {kept} judged relevant, "
                f"{with_skills} with skills named"
            )
    elif node == "aggregate":
        stats = update.get("stats")
        if stats is not None:
            print(f"[aggregate] {stats.relevant_postings} relevant postings analysed")
        for note in update.get("assumptions", []):
            print(f"[aggregate] {note}")
    elif node == "broaden":
        for change in update.get("assumptions", []):
            print(f"[broaden] {change}")
    for error in update.get("errors", []) if isinstance(update, dict) else []:
        print(f"[{node}] error: {error}")


def _model(reply: AIMessage) -> str:
    """Which model answered, so a silent switch to the backup model is visible in the trace."""
    meta = reply.response_metadata or {}
    return str(meta.get("model_name") or meta.get("model") or "model")


def _text(message: Any) -> str:
    """Message text, whether the provider returned a string or a list of parts."""
    content = getattr(message, "content", "")
    if isinstance(content, list):
        content = " ".join(
            part.get("text", "") if isinstance(part, dict) else str(part) for part in content
        )
    return " ".join(str(content).split())


def market_lines(stats: MarketStats) -> list[str]:
    """The computed market numbers, each with how many postings stand behind it."""
    n = stats.relevant_postings
    lines = [
        f"Demand: {n} relevant postings from {stats.distinct_employers} employers; "
        f"posted in last 7 days {stats.share_last_7_days:.0%}, 14 days "
        f"{stats.share_last_14_days:.0%}, 30 days {stats.share_last_30_days:.0%}, "
        f"older {stats.share_older_than_30_days:.0%}"
    ]
    if stats.top_employers:
        top = ", ".join(f"{e.name} ({e.count})" for e in stats.top_employers)
        lines.append(f"Top employers: {top}")
    pay = stats.salary
    if pay is None:
        lines.append("Pay: no usable disclosed salaries")
    else:
        lines.append(
            f"Pay ({pay.currency}, annual): median {pay.median:,.0f}; middle 50% "
            f"{pay.p25:,.0f} to {pay.p75:,.0f}; from {len(pay.posting_ids)} salaries; "
            f"{pay.disclosure_share:.0%} of postings disclose pay"
        )
    if stats.skills:
        top_skills = ", ".join(f"{s.skill} {s.share:.0%} ({s.count})" for s in stats.skills[:8])
        lines.append(f"Top skills (share of {n} postings): {top_skills}")
    return lines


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
    if plan is not None:
        lines.append(
            f"Postings: fetched {state.get('fetched_count', 0)}, relevant after dedupe "
            f"{len(state.get('postings') or [])} (need {plan.min_relevant}); "
            f"tool calls {state.get('api_calls', 0)}; retries {state.get('fetch_attempt', 0)}; "
            f"coverage {'ok' if state.get('coverage_ok') else 'thin'}"
        )
    stats = state.get("stats")
    if stats is not None:
        lines += market_lines(stats)
    for title, items in (("Assumptions", "assumptions"), ("Errors", "errors")):
        values = state.get(items) or []
        lines.append(f"{title}:" + ("" if values else " none"))
        lines += [f"  - {value}" for value in values]
    return "\n".join(lines)


def _write_outputs(out: Path, state: dict, thread_id: str) -> None:
    """brief.json and brief.md (one MarketBrief, two formats), questions.md, and run.json
    with the state behind the brief."""
    out.mkdir(parents=True, exist_ok=True)

    def dump(value: Any) -> Any:
        return value.model_dump(mode="json") if hasattr(value, "model_dump") else value

    record = {
        "thread_id": thread_id,
        "raw_request": state.get("raw_request"),
        "request": dump(state.get("request")),
        "qa_log": [dump(qa) for qa in state.get("qa_log") or []],
        "search_plan": dump(state.get("search_plan")),
        "stats": dump(state.get("stats")),
        "assumptions": state.get("assumptions") or [],
        "errors": state.get("errors") or [],
    }
    (out / "run.json").write_text(json.dumps(record, indent=2, ensure_ascii=False), "utf-8")
    qa_lines = [f"# Questions asked\n\nRequest: {state.get('raw_request')}\n"]
    qa_lines += [
        f"- Round {qa.round}: {qa.question}\n  - Answer: {qa.answer}"
        + (" (default applied)" if qa.used_default else "")
        for qa in state.get("qa_log") or []
    ] or ["No clarifying questions were needed."]
    (out / "questions.md").write_text("\n".join(qa_lines) + "\n", "utf-8")
    brief = state.get("brief")
    if brief is not None:
        (out / "brief.json").write_text(brief.model_dump_json(indent=2), "utf-8")
        (out / "brief.md").write_text(to_markdown(brief), "utf-8")


def open_store(path: Path, stack: ExitStack) -> SqliteStore:
    """A SQLite-backed Store, so preferences survive between separate CLI runs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    store = stack.enter_context(SqliteStore.from_conn_string(str(path)))
    store.setup()  # Creates the tables on first use; a no-op afterwards.
    return store


def open_shared_store(path: Path) -> SqliteStore:
    """A SQLite Store that stays open for a long-lived server, such as the web UI.

    Unlike open_store, nothing closes it: it lives as long as the process. It is safe
    across the server's threads because the connection is not tied to one thread
    (check_same_thread=False) and SqliteStore takes its own lock around every call.
    The settings match SqliteStore.from_conn_string."""
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
    store = SqliteStore(conn)
    store.setup()  # Creates the tables on first use; a no-op afterwards.
    return store


def run_config(
    thread_id: str, settings: Settings, *, client: AdzunaClient | None, auto_approve: bool
) -> dict:
    """The config for every invoke of one run. max_concurrency caps how many analysis
    batches call the LLM at once, to stay inside the free tier's per-minute limit."""
    return {
        "configurable": {
            "thread_id": thread_id,
            "auto_approve_plan": auto_approve,
            "adzuna_client": client,
            "max_api_calls": settings.max_api_calls_per_run,
        },
        "max_concurrency": settings.llm_max_concurrency,
    }


def main(argv: list[str] | None = None, input_fn: InputFn = input) -> int:
    if hasattr(sys.stdout, "reconfigure"):  # Windows consoles default to cp1252.
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(prog="python -m scout.cli", description=__doc__.split("\n")[0])
    parser.add_argument("request", help='Hiring request, e.g. "Data Analyst, Bangalore".')
    parser.add_argument("--answers", help="JSON list (or file) of resume values, one per pause.")
    parser.add_argument("--auto-approve", action="store_true", help="Skip the plan review.")
    parser.add_argument("--user-id", default="local", help="Key for saved preferences.")
    parser.add_argument("--out", type=Path, help="Folder for brief.json, brief.md and more.")
    parser.add_argument(
        "--memory", type=Path, default=Path(MEMORY_PATH), help="SQLite file for preferences."
    )
    parser.add_argument("--no-memory", action="store_true", help="Do not read or save them.")
    args = parser.parse_args(argv)

    load_env()
    try:
        validate_env()  # Fail fast with a clear message before any work starts.
    except MissingConfigError as exc:
        print(f"Setup problem: {exc}")
        return 2
    try:
        scripted = _load_scripted(args.answers)
    except (OSError, ValueError) as exc:
        print(f"--answers must be a JSON list or a JSON file: {exc}")
        return 2

    settings = validate_env()
    with ExitStack() as stack:
        store = None if args.no_memory else open_store(args.memory, stack)
        graph = build_graph(store=store)
        thread_id = uuid.uuid4().hex
        print(f"Request: {args.request}\nThread:  {thread_id}")

        # One jobs-API client per run: its call counter is this run's budget.
        client = stack.enter_context(
            AdzunaClient(
                settings.adzuna_app_id,
                settings.adzuna_app_key,
                max_calls=settings.max_api_calls_per_run,
            )
        )
        config = run_config(thread_id, settings, client=client, auto_approve=args.auto_approve)
        result = run_request(
            graph,
            args.request,
            config,
            lambda payload: respond(payload, scripted, input_fn),
            user_id=args.user_id,
        )
        state = result.state
        print(summarise(state, thread_id))
        print(f"Jobs API HTTP requests this run: {client.calls_made} (cache hits are free)")
        if store is not None:
            saved = store.get(namespace(args.user_id), PREFERENCES_KEY)
            remembered = dict(saved.value) if saved else "none"
            print(f"Saved preferences for user {args.user_id!r}: {remembered}")
    brief = state.get("brief")
    if brief is not None:
        print("\n" + to_markdown(brief))
    if args.out:
        _write_outputs(args.out, state, thread_id)
        print(f"Saved brief.json, brief.md, questions.md and run.json to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
