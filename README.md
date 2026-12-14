# Talent Market Scout Agent

[![Open the live app](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://market-scout.streamlit.app/)
[![CI](https://github.com/Martian172/talent-market-scout/actions/workflows/ci.yml/badge.svg)](https://github.com/Martian172/talent-market-scout/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB)
![LangGraph](https://img.shields.io/badge/LangGraph-1.3-1C3C3C)

A human-in-the-loop LangGraph agent that turns a hiring request such as "Data Analyst,
Bangalore" into an evidence-backed market brief built from live job postings: how much
demand there is, what the role pays, which skills employers ask for, and how hard the
role will be to fill. When the request is vague ("Engineer, Texas") it stops, asks 1-3
questions, and resumes where it paused. Every number in the brief is counted in Python
from real postings, and you can open the postings behind it.

**Live app: [market-scout.streamlit.app](https://market-scout.streamlit.app/)** ·
[Sample runs](samples/) · [Write-up](docs/writeup.md) · [Graph](#graph) ·
[Requirements checklist](#requirements-checklist)

![A market brief in the web app: summary, hiring outlook and headline numbers](docs/screenshots/04-brief.png)

## Try it in one minute

1. Open the [live app](https://market-scout.streamlit.app/). If it has been idle, it
   takes about 30 seconds to wake up.
2. Click the **Engineer · Texas** example, then **Scout the market**.
3. The agent pauses and asks which kind of engineer and which part of Texas. Answer, or
   leave a box empty to accept its suggestion, and click **Continue**.
4. It pauses again to show its search plan. Approve it, or edit the titles, place or
   date range.
5. About 15-20 seconds later the brief opens: a summary, the hiring outlook, headline
   numbers, and tabs for findings, charts, job-ad advice, the postings and the run
   notes. Download it as JSON or Markdown.

**Data Analyst · Bangalore** is clear, so it skips the questions and goes straight to
the plan.

## Screenshots

| | |
| --- | --- |
| ![The request page](docs/screenshots/01-request.png) | ![The clarifying pause](docs/screenshots/02-clarify.png) |
| **Request.** Role, place and optional details, examples, and saved preferences. | **Pause 1: clarify.** A vague request gets 1-3 questions, each with a suggested answer. |
| ![The plan review pause](docs/screenshots/03-plan-review.png) | ![The market charts](docs/screenshots/05-charts.png) |
| **Pause 2: plan review.** Approve or edit the search before any API call. | **Market charts.** Posting age, top employers, skills and the pay range. |
| ![The postings behind the numbers](docs/screenshots/06-postings.png) | ![The run notes](docs/screenshots/07-run-notes.png) |
| **Postings.** Every posting a number is built on, plus the ones filtered out and why. | **Run notes.** Questions and answers, assumptions, and how often the search broadened. |

## What it does

1. **Reads the request** into a typed `HiringRequest`: role, location, and optional
   seniority, remote or on-site, and currency.
2. **Checks it is clear.** Simple rules catch the cases that are certainly ambiguous
   (a one-word role such as "Engineer", a whole US state, an unknown or unsupported
   country, or "remote" with no country). The LLM catches the rest. If anything is
   unclear, the graph pauses with `interrupt()` and resumes with `Command(resume=...)`.
3. **Plans the search** (title variants, place, last 30 days, a target of 80 postings)
   and, optionally, pauses again so the user can approve or edit the plan.
4. **Fetches postings.** The model decides which `search_jobs` tool calls to make (the
   Adzuna jobs search, bound with `bind_tools`). Code deduplicates the results and
   drops titles that are clearly another job.
5. **Checks coverage.** With fewer than 30 relevant postings it broadens the search,
   at most twice, and then continues and says so in the brief.
6. **Analyses the postings** in parallel batches of 50 (`Send`) when there are more
   than 200. The LLM only judges relevance and reads skills. Python computes every
   count, median, percentile and share, and keeps the posting ids behind each one.
7. **Writes the brief.** Code decides each insight's numbers, confidence and evidence
   count. The LLM only words them, and a checker rejects any number not in that
   insight's own facts. The brief comes out as JSON and Markdown from one
   `MarketBrief` model.
8. **Remembers preferences** (currency, country, seniority) in a SQLite-backed
   LangGraph Store, but only values the user stated, never the agent's defaults. The
   CLI keys them by `--user-id`; the web UI by a private memory code.

## Graph

![The agent graph](docs/graph.png)

The two decisions are conditional edges. `route_after_assess` sends the run to the
pause or straight to planning. `route_after_coverage` broadens the search or moves on
to analysis. Routing lives in edges, not inside nodes, so it is visible here and tested
on its own. (The Mermaid source is in [`docs/graph.mmd`](docs/graph.mmd).)

## Requirements checklist

Each line points to where it is done, so it can be checked in the code.

**Core**

| Requirement | How it is met | Where |
| --- | --- | --- |
| LangGraph `StateGraph` with a typed state | `ScoutState` (TypedDict), every field commented, with reducers for postings, batch results, errors and notes | `src/scout/state.py`, `src/scout/graph.py` |
| Clarifying pause with `interrupt()` | `ask_user` does nothing but call `interrupt()`; resumed with `Command(resume={"answers": [...]})` | `src/scout/nodes/ask_user.py`, `src/scout/cli.py`, `app/streamlit_app.py` |
| Checkpointer, same thread on resume | `MemorySaver`, and every run has its own `thread_id` | `src/scout/graph.py` (`make_checkpointer`) |
| Two routing decisions as conditional edges | `route_after_assess` (clarify or skip) and `route_after_coverage` (broaden, at most twice, or analyse) | `src/scout/graph.py` |
| Jobs API as a LangChain `@tool`, bound to the model | `search_jobs` is a `@tool`; the search agent uses `bind_tools` and decides the calls; `ToolNode` runs them | `src/scout/tools/adzuna.py`, `src/scout/llm.py`, `src/scout/nodes/search_agent.py` |
| Structured output through Pydantic | Every LLM call returns a Pydantic model via `with_structured_output`; nothing is parsed from free text | `src/scout/llm_calls.py`, `src/scout/schemas.py` |
| Brief as JSON and Markdown | Summary, insights (confidence + posting count), recommendations, one outlook label with a reason, run notes | `src/scout/nodes/write_brief.py`, `src/scout/render.py` |
| Demand, pay and skills analysis | Counts, freshness, top employers; median and middle 50% in one currency and period, disclosure share; skills counted once per posting with variants merged | `src/scout/analysis/` |
| Batches above 200 postings | Batches of 50 fanned out in parallel, results merged in Python | `src/scout/graph.py` (`route_to_batches`), `src/scout/nodes/analyse_batch.py` |
| Edge cases | Large, tiny and empty result sets, vague answers, hourly/annual/missing pay, rate limits and timeouts: each has a test | `tests/test_edge_cases.py`, [table below](#edge-cases-handled) |

**Extras**

| Extra | Status | Where |
| --- | --- | --- |
| Web UI that handles the pauses | Done: both pauses, progress, charts, downloads | `app/streamlit_app.py` |
| Deployed app | Done: [market-scout.streamlit.app](https://market-scout.streamlit.app/) | Streamlit Community Cloud |
| Second pause: approve or edit the plan | Done (`review_plan`, a second `interrupt()`) | `src/scout/nodes/review_plan.py` |
| Parallel batch analysis with `Send` | Done | `src/scout/graph.py` |
| Retries and a fallback model | Done: a retry that is told what was wrong, then a different model (Groq ↔ Gemini), then a rule-only brief | `src/scout/llm.py` |
| Long-term memory with a LangGraph Store | Done: `SqliteStore`, keyed by user id or a private memory code | `src/scout/nodes/intake.py`, `src/scout/nodes/save_memory.py` |

**Deliverables**

| Deliverable | Where |
| --- | --- |
| Public repo, README, `.env.example`, no secrets | This repo; keys live only in `.env` (gitignored) or the host's secrets |
| Two sample runs (brief JSON + Markdown, questions asked) | [`samples/data-analyst-bangalore`](samples/data-analyst-bangalore) (clear, no pause) and [`samples/engineer-texas`](samples/engineer-texas) (asks questions) |
| One-page write-up | [`docs/writeup.md`](docs/writeup.md) |
| Tests and CI | 429 offline tests plus 3 live checks; GitHub Actions runs lint and tests on Python 3.11 and 3.13 |

## Tech stack

LangGraph 1.3 and LangChain 1.6 · Groq `gpt-oss-120b` (main) with Gemini 3.5 Flash-Lite (batch analysis and fallback) · Adzuna job search
API · Pydantic 2 · Streamlit and Altair · pytest, respx and ruff · GitHub Actions.

## Project layout

```text
src/scout/
  state.py, graph.py        typed state, nodes and edges, routing functions
  nodes/                    one file per node (ask_user and review_plan hold the pauses)
  tools/adzuna.py           search_jobs @tool and the HTTP client
  llm.py, llm_calls.py      model factory with retries and fallback; typed LLM calls
  analysis/                 pure Python: salary, skills, demand, confidence, outlook
  render.py, cli.py, ui.py  Markdown brief, terminal interface, web UI helpers
app/streamlit_app.py        the web UI
tests/                      offline tests with recorded Adzuna fixtures
samples/                    the two sample runs
docs/                       graph, write-up and screenshots
scripts/                    make samples, smoke run, record fixtures
```

## Architecture

| Part | Where | What it does |
| --- | --- | --- |
| State | `src/scout/state.py` | `ScoutState`, every field commented, with reducers for postings (dedupe), batch results, errors and notes |
| Graph | `src/scout/graph.py` | Nodes, edges, the routing functions, and the `Send` fan-out |
| Nodes | `src/scout/nodes/` | One file per node. `ask_user` and `review_plan` hold the two `interrupt()` calls |
| Tool | `src/scout/tools/adzuna.py` | `search_jobs` (`@tool`) and the HTTP client: 10 s timeout, 3 tries with backoff, a per-run call cap, a disk cache, and keys redacted from errors |
| LLM calls | `src/scout/llm_calls.py`, `src/scout/llm.py` | Small typed functions, each returning a Pydantic model via `with_structured_output`. Groq is the main model; Gemini Flash-Lite reads the posting batches and is the fallback |
| Analysis | `src/scout/analysis/` | Pure Python: salary (periods, outliers, currency), skills, demand, confidence, outlook |
| Brief | `src/scout/nodes/write_brief.py`, `src/scout/render.py` | Builds the `MarketBrief`, checks the LLM's wording, and renders Markdown |
| Interfaces | `src/scout/cli.py`, `app/streamlit_app.py` | Terminal and web, both driving the same graph |

## Setup

You need Python 3.11 or newer (tested on 3.13.5) and three free API keys.

```bash
git clone https://github.com/Martian172/talent-market-scout.git
cd talent-market-scout
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # Windows: copy .env.example .env
```

Then fill in `.env`:

| Variable | Where to get it |
| --- | --- |
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | Register at [developer.adzuna.com](https://developer.adzuna.com/) |
| `GROQ_API_KEY` (recommended) | [console.groq.com](https://console.groq.com/keys): the main model. Without it, Gemini Flash-Lite does everything, with no fallback |
| `GOOGLE_API_KEY` | [Google AI Studio](https://aistudio.google.com/apikey): Gemini Flash-Lite for the batch analysis and the fallback |

The other variables are optional. `LLM_MODEL`, `BATCH_MODEL` and `FALLBACK_MODEL`
choose the models; leave them empty for the fast defaults above. `LLM_MAX_CONCURRENCY` (default 2) and `MAX_API_CALLS_PER_RUN`
(default 20) protect the free quotas. A missing key stops the program at start-up
with a message naming the variable.

## Run

### CLI

```bash
python -m scout.cli "Data Analyst, Bangalore"
python -m scout.cli "Engineer, Texas"                    # asks questions in the terminal
python -m scout.cli "Engineer, Texas" --auto-approve \
  --answers '[{"answers": ["software", "Austin"]}]' --out runs/texas
```

`--auto-approve` skips the plan review. `--answers` gives scripted resume values, one
per pause. `--out` writes `brief.json`, `brief.md`, `questions.md` and `run.json`.
`--user-id` picks whose saved preferences to use, and `--no-memory` turns memory off.

### Web UI

```bash
streamlit run app/streamlit_app.py
```

The page opens at market-scout.streamlit.app . Fill in the role and location, or pick one of
the examples under the form (hover one to see which path it shows); seniority, work
mode and currency are under **More options**. Then press **Scout the market**. When the agent needs more detail it shows
the clarifying questions; leave a box empty to accept the suggestion. If "Let me review
the search plan" is on, it then shows the plan, which you can approve or edit. Progress
is shown step by step.

The brief opens with a summary, the hiring outlook and four headline numbers, then five
tabs:

- **Findings:** each finding with its confidence and the postings behind it.
- **Market charts:** posting age, top employers, skills and the pay range, each
  also available as a table.
- **For the job ad:** the suggested title, salary band and lead skills.
- **Postings:** the postings every number is built on, and a **Filtered out** list of
  every fetched posting that was left out, with the reason: a different job title, a
  duplicate, or judged a different role by the model. Fetched = analysed + filtered
  out, so the gap between the two counts is explained posting by posting.
- **Run notes:** questions asked, assumptions, errors and the steps taken.

The brief can be downloaded as JSON or Markdown. Each browser session can start 5 runs,
to protect the API quotas. The theme is in `.streamlit/config.toml`.

**Remembering preferences.** In the **Your saved preferences** card, click **Get a code**
(or tick **Remember my preferences** before a search) for a private memory code, such
as `scout-7fk3-q9p2`.
Paste it next time and the currency, country and seniority you gave are filled in for
you; the run notes say "Used your saved preference ...". **Check** shows
what is saved for a code without running a search, and **Forget…** deletes it.

- **What is stored:** only those three preferences. Searches and briefs are never
  stored; they stay in your own browser session.
- **The code is the only key**, so treat it like a password: anyone who has it gets
  those preferences.
- **The Store keeps only a hash of the code**, in the same SQLite file as the CLI
  (`.cache/scout_memory.sqlite`), so preferences survive a server restart.
- **Runs without a code are never remembered.**
- **On Streamlit Community Cloud** the disk is reset when the app redeploys, so saved
  preferences last until then.

### Samples and smoke run

```bash
python scripts/make_samples.py   # rewrites samples/ from live data
python scripts/smoke.py          # 7 live edge-case requests, one line each
```

The committed samples were made with `LLM_MODEL=google_genai:gemini-3.5-flash-lite`,
because the default main model and Groq were out of free daily quota that day. The
numbers come from Python either way; only the wording comes from the model.

### LangGraph Studio

`langgraph.json` points to `src/scout/studio.py`, which compiles the same graph without
a checkpointer, because the LangGraph server brings its own.

## Deploy (Streamlit Community Cloud)

The app runs at **[market-scout.streamlit.app](https://market-scout.streamlit.app/)**
and redeploys on every push to `main`. The app notices when a push changes the agent
code under `src/scout` and reloads it, so no manual reboot is needed. To deploy your
own copy:

1. Fork or push the repository to GitHub as a public repo.
2. At [share.streamlit.io](https://share.streamlit.io), choose **Create app**, pick the
   repo and branch `main`, and set the main file to `app/streamlit_app.py`. Under
   **Advanced settings**, choose Python 3.13.
3. In the app's **Secrets** panel, paste the keys in TOML form, each value in double
   quotes (numbers too). Keys go here only, never in the repo:

   ```toml
   ADZUNA_APP_ID = "..."
   ADZUNA_APP_KEY = "..."
   GOOGLE_API_KEY = "..."
   GROQ_API_KEY = "..."
   ```

4. Deploy. The app reads the keys from `st.secrets` when deployed and from `.env`
   locally. Saved preferences go to a SQLite file on the server's disk, which
   Streamlit Community Cloud resets when the app redeploys or restarts.

## How the pause works

The graph is compiled with a checkpointer (`MemorySaver`), and every run has a
`thread_id`. The `ask_user` node does nothing before calling `interrupt(payload)`,
because LangGraph re-runs a paused node from the top when it resumes. The run stops,
and the checkpointer keeps its state. The caller shows the payload's questions, then
calls `graph.invoke(Command(resume={"answers": [...]}), config)` with the same
`thread_id`. `interrupt()` returns those answers, and `apply_answers` folds them into
the request.

A vague answer ("not sure") gets one follow-up round. After that, the question's
stated default is used and written in the brief's run notes. If the LLM fails while
applying answers, code applies them by the field each question is about, so answers
are never lost. The plan review is a second `interrupt()` in `review_plan`. Each
payload carries a `kind` (`clarify` or `plan_review`), so the CLI and the web UI know
which inputs to show.

## Confidence and outlook thresholds

All thresholds are in `src/scout/config.py`. Confidence is decided by code, never by
the LLM:

| Tag | Rule | Why |
| --- | --- | --- |
| High | 30+ supporting postings and a consistent signal: a skill in 40%+ of postings, or pay from 20+ disclosed salaries with a P25-P75 spread under 50% of the median | At 30+ a share or median moves little when a few postings change |
| Medium | 10-29 postings, or 30+ with a mixed signal | Enough to see a direction, not to rely on the exact number |
| Low | Under 10 postings, or any search that came back short after broadening | Very few postings are noise, and saying so is honest |

The hiring outlook is exactly one label. Postings show demand, not supply, so each rule
reads a demand signal. Both time signals are measured over the last 30 days, so a
search broadened to 60 days does not change the label.

| Label | Rule |
| --- | --- |
| Hard to fill | 40%+ of postings are older than 21 days (roles staying open), or fewer than 15 relevant postings after broadening or after the relevance check (a rare role), or no postings at all |
| Competitive | 15+ employers hiring and 50%+ of postings from the last 14 days |
| Favourable | Neither |

## Edge cases handled

Every case below has a test in `tests/test_edge_cases.py` that runs the graph to a
valid brief.

| Case | What the agent does |
| --- | --- |
| More than 200 postings | Batches of 50 in parallel with `Send`, descriptions trimmed to 600 characters, counts merged in Python |
| Few postings (niche role, small place) | Broadens twice (more titles and 60 days, then a wider area without seniority), continues, tags insights Low, and says so |
| No postings | No LLM analysis. The brief says what happened and what to try |
| Vague request or answer | Pauses with 1-3 questions, one follow-up round, then the stated defaults |
| Hourly, monthly or annual pay | Detects the period from the text and the size of the figure, then annualises (hour x 2,080, day x 260, week x 52, month x 12) |
| Missing pay or outliers | Excluded from percentiles, with the disclosure share reported. Outliers are dropped by 1.5 x IQR |
| Adzuna-estimated salaries | Left out of pay figures and counted in the notes |
| Another currency requested | Converted with dated ECB rates (as of 2026-12-11), with the rate logged |
| Rate limits, timeouts, 5xx | Retries with backoff. Errors are recorded in the run notes, and the run carries on with what it has |
| Bad or missing API keys, call budget used | Stops searching at once (no retries) and the brief names the setup problem |
| Unsupported country ("Nurse, Lagos") | Asks first. If the country is still unsupported, makes no API call and explains the data gap |
| Remote requests | Asks which country, adds "remote" to every search, and counts postings that mention remote work |
| Duplicate or off-target postings | Dedupe by id and by title, company and place. Off-target titles are filtered, then the LLM judges relevance |
| Malformed LLM output | One retry with the validation error fed back, then the other model, then a rule-only brief. A quota error or a hung call benches that model for 10 minutes |

## Tests

```bash
pytest -q             # offline: LLM calls are faked, Adzuna responses are recorded fixtures
pytest -q -m live     # 3 live checks against Adzuna and the LLMs (uses quota)
ruff check . && ruff format --check .
```

## Cost and quota

- **Adzuna:** the free tier allows about 1,000 calls a month. Each run makes at most 20
  (`MAX_API_CALLS_PER_RUN`), and repeated searches are served from `.cache/adzuna`.
- **Models:** Groq is the main model because it answers in 1-2 seconds; Gemini 3.8
  Flash on the free tier often ran out of daily quota or hung for 30 seconds and more.
  At most 2 calls run at once. A call has a 25-second hard deadline, a refused or hung
  model is skipped for 10 minutes, and the provider clients do not wait out "retry
  later" themselves, so a run takes about 25-30 seconds.
- **The web app** limits each browser session to 5 runs.

## Known limitations

- **Postings show demand, not supply.** Nobody publishes how many candidates exist, so
  the outlook is an inference from demand signals.
- **Skills are thin.** Adzuna returns about 500 characters of each description, so many
  postings name no skill and skill shares are a floor. Remote counts are a floor for
  the same reason.
- **Few employers disclose pay** in some markets (10% in the Bangalore sample), so pay
  confidence is often Low.
- **The number check** blocks wrong numbers, number words, scale words and trend
  claims. A claim with no number in it can still pass.
- **Memory on the web app** is a SQLite file on the server's disk. It survives
  restarts of the process, but Streamlit Community Cloud wipes the disk when the app
  redeploys, so saved preferences last until then. Paused web runs live in memory
  (`MemorySaver`) and are lost on a restart.
- **Free-tier rate limits** can slow back-to-back runs. Each fallback is recorded in
  the run notes.
