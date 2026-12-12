"""Live smoke run: seven requests that hit the edge cases, end to end, with real APIs.

    python scripts/smoke.py            # all seven
    python scripts/smoke.py "Nurse, Lagos"

Each request runs on its own thread with its own jobs-API client and call budget, with
the plan auto-approved and clarify questions answered from a script. A script matches
keywords in each question rather than its exact wording, because the LLM words the
questions; anything unmatched gets an empty answer, so the question's default is used.
No memory store: every request starts clean. Outputs go to .cache/smoke/<request>/.

Prints one line per request, then a table:
request | paused? | postings | retries | outlook | errors
A crash is caught and shown in the table, and makes the exit code 1.
"""

from __future__ import annotations

import re
import sys
import time
import traceback
import uuid
from contextlib import ExitStack
from pathlib import Path
from typing import Any

from scout.cli import _kind, _write_outputs, run_config, run_request
from scout.config import load_env, validate_env
from scout.graph import build_graph
from scout.tools.adzuna import AdzunaClient

OUT = Path(__file__).resolve().parent.parent / ".cache" / "smoke"

# request -> [(keyword in the question, answer)]. First matching keyword wins.
REQUESTS: dict[str, list[tuple[str, str]]] = {
    "Data Analyst, Bangalore": [],
    "Engineer, Texas": [("engineer", "Software engineer"), ("texas", "Austin")],
    "Actuary, Pune": [],
    "Nurse, London": [],
    "Manager, California": [("manager", "Product manager"), ("california", "San Francisco")],
    "Rust developer, remote": [("country", "United States")],
    # Insist on Nigeria, which Adzuna does not cover: the brief must explain the gap.
    "Nurse, Lagos": [("country", "Lagos, Nigeria"), ("lagos", "Lagos, Nigeria")],
}


def answerer(script: list[tuple[str, str]], log: list[str]):
    """A resume function for run_request: clarify answers from the script, plan review
    approved (normally skipped by auto-approve), anything else empty."""

    def answer(payload: Any) -> Any:
        if _kind(payload) == "clarify":
            answers = []
            for question in payload["questions"]:
                reply = next((a for key, a in script if key in question.casefold()), "")
                log.append(f"Q: {question} -> {reply or '(default)'}")
                answers.append(reply)
            return {"answers": answers}
        if _kind(payload) == "plan_review":
            return {"action": "approve"}
        return ""

    return answer


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.casefold()).strip("-")


def run_one(request: str, script: list[tuple[str, str]], settings) -> dict:
    """Run one request; return its table row. Never raises."""
    log: list[str] = []
    started = time.monotonic()
    row = {
        "request": request,
        "paused": "-",
        "postings": "-",
        "retries": "-",
        "outlook": "-",
        "errors": "-",
        "seconds": 0.0,
        "crashed": False,
    }
    try:
        with ExitStack() as stack:
            client = stack.enter_context(
                AdzunaClient(
                    settings.adzuna_app_id,
                    settings.adzuna_app_key,
                    max_calls=settings.max_api_calls_per_run,
                )
            )
            thread_id = uuid.uuid4().hex
            config = run_config(thread_id, settings, client=client, auto_approve=True)
            result = run_request(build_graph(), request, config, answerer(script, log), show=False)
            _write_outputs(OUT / slug(request), result.state, thread_id)
        brief = result.state.get("brief")
        errors = list(result.state.get("errors") or [])
        row.update(
            paused="yes (" + ", ".join(result.pauses) + ")" if result.pauses else "no",
            postings=(
                f"{brief.run_notes.postings_analysed} of {brief.run_notes.postings_fetched}"
                if brief
                else "no brief"
            ),
            retries=str(brief.run_notes.retries_used) if brief else "-",
            outlook=brief.hiring_outlook.label if brief else "NO BRIEF",
            errors=str(len(errors)) + (f": {errors[0][:70]}" if errors else ""),
        )
        row["crashed"] = brief is None
    except Exception as exc:  # The point of the smoke run is to see this never happens.
        row.update(outlook="CRASH", errors=f"{type(exc).__name__}: {exc}"[:90], crashed=True)
        traceback.print_exc()
    row["seconds"] = round(time.monotonic() - started, 1)
    for line in log:
        print(f"    {line}")
    print(
        f"{row['request']} | {row['paused']} | {row['postings']} | {row['retries']} | "
        f"{row['outlook']} | {row['errors']} | {row['seconds']} s",
        flush=True,
    )
    return row


def table(rows: list[dict]) -> str:
    head = "| request | paused? | postings (analysed of fetched) | retries | outlook | errors |"
    lines = [head, "|---|---|---|---|---|---|"]
    for r in rows:
        cells = [r["request"], r["paused"], r["postings"], r["retries"], r["outlook"], r["errors"]]
        lines.append("| " + " | ".join(str(c).replace("|", "/") for c in cells) + " |")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    load_env()
    settings = validate_env()
    chosen = {r: REQUESTS.get(r, []) for r in argv} if argv else REQUESTS
    rows = [run_one(request, script, settings) for request, script in chosen.items()]
    print("\n" + table(rows))
    return 1 if any(r["crashed"] for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
