"""Write the two sample runs in samples/ from live data.

    python scripts/make_samples.py

"Data Analyst, Bangalore" is clear, so it should run straight through with no question.
"Engineer, Texas" is vague: it pauses, and the script answers "software engineer" and
"Austin". The plan review is auto-approved in both, so the clear run does not pause.
Each sample folder gets brief.json and brief.md (one MarketBrief in two formats),
questions.md (the questions and answers, or a note that none were needed) and
run.json (the request, plan, statistics with posting ids, assumptions and errors).
"""

from __future__ import annotations

import sys
import uuid
from contextlib import ExitStack
from pathlib import Path

from scout.cli import _write_outputs, keyword_answers, run_config, run_request, summarise
from scout.config import load_env, validate_env
from scout.graph import build_graph
from scout.tools.adzuna import AdzunaClient

SAMPLES = Path(__file__).resolve().parent.parent / "samples"

# folder -> (request, [(keyword in the question, answer)])
RUNS: dict[str, tuple[str, list[tuple[str, str]]]] = {
    "data-analyst-bangalore": ("Data Analyst, Bangalore", []),
    "engineer-texas": (
        "Engineer, Texas",
        [("engineer", "software engineer"), ("texas", "Austin"), ("city", "Austin")],
    ),
}


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    load_env()
    settings = validate_env()
    for folder, (request, script) in RUNS.items():
        log: list[str] = []
        thread_id = uuid.uuid4().hex
        with ExitStack() as stack:
            client = stack.enter_context(
                AdzunaClient(
                    settings.adzuna_app_id,
                    settings.adzuna_app_key,
                    max_calls=settings.max_api_calls_per_run,
                )
            )
            config = run_config(thread_id, settings, client=client, auto_approve=True)
            result = run_request(
                build_graph(), request, config, keyword_answers(script, log), show=False
            )
        print(f"\n### {request}  (pauses: {result.pauses or 'none'})")
        for line in log:
            print(f"  {line}")
        print(summarise(result.state, thread_id))
        _write_outputs(SAMPLES / folder, result.state, thread_id)
        print(f"Wrote {SAMPLES / folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
