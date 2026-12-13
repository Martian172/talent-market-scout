# Talent Market Scout Agent

[![CI](https://github.com/Martian172/talent-market-scout/actions/workflows/ci.yml/badge.svg)](https://github.com/Martian172/talent-market-scout/actions/workflows/ci.yml)

A LangGraph agent that turns a hiring request such as "Data Analyst, Bangalore" into an
evidence-backed market brief built from live job postings: how much demand there is,
what the role pays, which skills employers ask for, and how hard the role will be to
fill. When the request is vague ("Engineer, Texas") it stops and asks 1-3 questions,
then resumes where it paused.

- **Live app:** not deployed yet. See [Deploy](#deploy-streamlit-community-cloud).
- **Samples:** [`samples/`](samples/) holds one clear run and one run that asked
  questions, each as `brief.json`, `brief.md` and `questions.md`.
- **Write-up:** [`docs/writeup.md`](docs/writeup.md).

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

## Architecture

| Part | Where | What it does |
| --- | --- | --- |
| State | `src/scout/state.py` | `ScoutState`, every field commented, with reducers for postings (dedupe), batch results, errors and notes |
| Graph | `src/scout/graph.py` | Nodes, edges, the routing functions, and the `Send` fan-out |
| Nodes | `src/scout/nodes/` | One file per node. `ask_user` and `review_plan` hold the two `interrupt()` calls |
| Tool | `src/scout/tools/adzuna.py` | `search_jobs` (`@tool`) and the HTTP client: 10 s timeout, 3 tries with backoff, a per-run call cap, a disk cache, and keys redacted from errors |
| LLM calls | `src/scout/llm_calls.py`, `src/scout/llm.py` | Small typed functions, each returning a Pydantic model via `with_structured_output`. Gemini is the main model and Groq the fallback |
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
| `GOOGLE_API_KEY` | [Google AI Studio](https://aistudio.google.com/apikey) (Gemini, free tier) |
| `GROQ_API_KEY` (optional, recommended) | [console.groq.com](https://console.groq.com/keys): the fallback model |

The other variables are optional. `LLM_MODEL`, `BATCH_MODEL` and `FALLBACK_MODEL`
choose the models. `LLM_MAX_CONCURRENCY` (default 2) and `MAX_API_CALLS_PER_RUN`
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

The page opens at http://localhost:8501. Fill in the role and location, or pick one of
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

1. Push the repository to GitHub as a public repo.
2. At [share.streamlit.io](https://share.streamlit.io), choose **Create app**, pick the
   repo and branch `main`, and set the main file to `app/streamlit_app.py`. Under
   **Advanced settings**, choose Python 3.13.
3. In the app's **Secrets** panel, paste the keys in TOML form. Keys go here only, never
   in the repo:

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
| Malformed LLM output | One retry with the validation error fed back, then Groq, then a rule-only brief. A daily-quota error sends calls straight to Groq for 10 minutes |

## Tests

```bash
pytest -q             # offline: LLM calls are faked, Adzuna responses are recorded fixtures
pytest -q -m live     # 3 live checks against Adzuna and the LLMs (uses quota)
ruff check . && ruff format --check .
```

## Cost and quota

- **Adzuna:** the free tier allows about 1,000 calls a month. Each run makes at most 20
  (`MAX_API_CALLS_PER_RUN`), and repeated searches are served from `.cache/adzuna`.
- **Gemini:** the free tier has low per-minute and per-day limits, so at most 2 calls
  run at once. When the daily quota is used up, Groq answers instead.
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
- **Memory on the web app** lasts only as long as the server process. The CLI keeps it
  in SQLite (`.cache/scout_memory.sqlite`).
- **Free-tier rate limits** can slow back-to-back runs. Each fallback is recorded in
  the run notes.
