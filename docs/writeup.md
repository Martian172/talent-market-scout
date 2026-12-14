# Talent Market Scout: write-up

## Architecture

The agent is a LangGraph `StateGraph` over one typed state (`ScoutState`, every field
commented). Each step is a small node:

- intake, assess, ask_user and apply_answers turn the request into a clear one;
- plan and review_plan decide the search;
- a search agent works with `ToolNode`, collect, coverage and broaden to fetch postings;
- analyse_batch, aggregate and write_brief turn postings into the brief;
- save_memory stores the user's preferences.

The two decisions are conditional edges, so they show in the graph picture and are
tested on their own. `route_after_assess` decides whether to pause. `route_after_coverage`
decides whether to broaden, at most twice, or move on.

The model decides which `search_jobs` calls to make, through `bind_tools`, and code
fixes the place, country and dates. Above 200 postings, `Send` fans the analysis out in
batches of 50.

I split the work by what each side does reliably:

- **The LLM reads and words:** it parses the request, judges relevance, extracts
  skills and words the brief, always as a Pydantic model from
  `with_structured_output`.
- **Python counts:** medians, percentiles, shares, confidence tags and the outlook
  label. Every number keeps the posting ids behind it. A checker compares each
  sentence the LLM writes with that insight's own facts, and rejects wrong numbers,
  number words and invented trends.

## Human-in-the-loop

`ask_user` does nothing but call `interrupt()`, because a node re-runs from the top
when it resumes. The graph has a `MemorySaver` checkpointer and each run a `thread_id`.
Resuming with `Command(resume={"answers": [...]})` continues the same thread.

Rules catch the ambiguities that are certain (a one-word role, a whole US state, an
unknown country, "remote" with no country), so the pause never depends on the model
noticing them. A vague answer gets one follow-up, then the stated default, which is
logged in the run notes. A second pause lets the user approve or edit the search plan.
Both interfaces read the pause's `kind` to know what to show.

## Failure modes (honest)

- **Demand, not supply.** Postings say nothing about how many candidates exist, so the
  outlook is an inference.
- **Thin skill data.** Adzuna returns about 500 characters of each description, so
  skill shares and remote counts are floors, and most skill insights are Low.
- **Pay is often undisclosed** (10% in the Bangalore sample), so pay confidence is
  often Low.
- **The number check has limits.** It cannot catch a wrong claim that contains no
  number.
- **Free tiers.** Gemini 3.8 Flash ran out of daily quota quickly and sometimes hung
  for 30 seconds or more, so Groq is now the main model and Gemini Flash-Lite the
  fallback. A refused or hung model is benched for 10 minutes, and every call has a
  25-second hard deadline. Free-tier rate limits can still slow back-to-back runs, and
  when the search model is limited the agent falls back to searching each title itself.
- **Live data varies.** The same request can give slightly different counts on
  different days.

## What's next

- Fetch full posting pages (where the terms allow) for richer skills.
- Store dated snapshots to show trends over time.
- Use a persistent checkpointer (Postgres) so paused web runs survive a restart.
