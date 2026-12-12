# Talent Market Scout Agent

Python 3.11 LangGraph + LangChain agent for the Joveo AI Enablement Intern assessment.
The full assessment text is in `.private/assessment.md` and the build plan in
`.private/build_plan.md`. Both are gitignored. Read the relevant section before each
phase. Never copy their text into tracked files.

## Hard requirements (never break)
- LangGraph `StateGraph` with a typed state in `src/scout/state.py`; every field commented.
- The clarify pause uses `interrupt()` in its own node and resumes with `Command(resume=...)`.
- Compile with a checkpointer (`MemorySaver`); every run uses a `thread_id`.
- Two routing decisions are conditional edges: `route_after_assess` and
  `route_after_coverage` (at most 2 broaden retries, then continue and say so).
- The Adzuna API is a LangChain `@tool` bound to the model with `bind_tools`;
  the model decides the calls.
- Every LLM output is a Pydantic model via `with_structured_output`. Never parse free text.
- The brief is JSON and Markdown: summary, insights (confidence + evidence count),
  recommendations, hiring outlook, run notes.
- No off-the-shelf salary or labour-market product. Use only Adzuna's job search
  endpoint, never its histogram, history or top-companies endpoints.
- Counts, medians, percentiles and shares are computed in Python from postings,
  never by the LLM. Every number keeps the posting IDs behind it.

## Engineering rules
- Secrets live only in `.env`. Never read it, print keys, or hardcode them.
- Every external call has a timeout, retry with backoff, and a graceful fallback.
  Nodes record errors in state instead of crashing the run.
- A node that calls `interrupt()` does nothing before it (nodes re-run from the top on resume).
- LLM calls live in `src/scout/llm_calls.py` as small typed functions so tests can patch them.
- Tests: unit tests for pure code; graph tests with patched LLM functions and recorded
  Adzuna fixtures; live tests marked `@pytest.mark.live` and skipped by default.
- Never delete, skip or weaken a test to make it pass. Never hardcode sample outputs.
- Small typed functions; docstrings explain why, not what.
- Before using a LangGraph or LangChain API, check the installed version and, if unsure,
  the current docs at docs.langchain.com.
- Work one phase at a time. Do not create files that belong to a later phase.

## Commands
- Install: `pip install -r requirements.txt`
- Tests: `pytest -q` (live: `pytest -q -m live`)
- Lint and format: `ruff check . --fix && ruff format .`
- CLI: `python -m scout.cli "Data Analyst, Bangalore"`
- UI: `streamlit run app/streamlit_app.py`
- Windows: always run Python tools through the venv, e.g. .venv\Scripts\python -m pytest -q
