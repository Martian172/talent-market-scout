"""ScoutState: the typed graph state shared by every node, with its reducers."""

from __future__ import annotations

import inspect
import operator
import re
from typing import Annotated, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel

from scout import schemas
from scout.schemas import (
    QA,
    BatchAnalysis,
    ClarityAssessment,
    FilteredPosting,
    HiringRequest,
    MarketBrief,
    MarketStats,
    Posting,
    SearchPlan,
)

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def _normalise(text: str | None) -> str:
    """Lowercase, turn punctuation into spaces and collapse whitespace."""
    return _NON_ALNUM.sub(" ", (text or "").casefold()).strip()


def posting_key(posting: Posting) -> tuple[str, str, str] | None:
    """Content key for spotting the same job under different ids.

    Returns None when there is neither a company nor a location: a bare title such as
    "Data Analyst" is too common to prove two postings are the same job.
    """
    company, location = _normalise(posting.company), _normalise(posting.location)
    if not company and not location:
        return None
    return (_normalise(posting.title), company, location)


def first_copy(existing: list[Posting], posting: Posting) -> Posting | None:
    """The posting in `existing` that `posting` repeats, by id or by content key, or None
    if it is new. The same test the dedupe reducer applies."""
    key = posting_key(posting)
    for other in existing:
        if other.id == posting.id or (key is not None and posting_key(other) == key):
            return other
    return None


def dedupe_postings(left: list[Posting] | None, right: list[Posting] | None) -> list[Posting]:
    """Reducer for `postings`: merge new postings into the existing list without repeats.

    Matches by id first, then by normalised title + company + location, so a retry or a
    second title variant never double-counts a job. The first copy wins and order is kept.
    """
    merged: list[Posting] = []
    seen_ids: set[str] = set()
    seen_keys: set[tuple[str, str, str]] = set()
    for posting in [*(left or []), *(right or [])]:
        key = posting_key(posting)
        if posting.id in seen_ids or (key is not None and key in seen_keys):
            continue
        merged.append(posting)
        seen_ids.add(posting.id)
        if key is not None:
            seen_keys.add(key)
    return merged


class ScoutState(TypedDict, total=False):
    """Everything one run knows. total=False because each node returns only what it changes.

    Store only what a later node reads: raw API JSON stays in the disk cache, not here.
    """

    # The user's words, kept unchanged for the run notes. Written by: intake.
    raw_request: str
    # Parsed role, location, country, seniority, work mode, currency and period.
    # Written by: intake, then apply_answers once the user has answered.
    request: HiringRequest
    # Key for long-term preferences in the Store. Written by: intake.
    user_id: str
    # Request fields the agent filled itself (a default or a saved preference), not the
    # user. save_memory never stores these, so a guess is not remembered as a preference.
    # Written by: intake and apply_answers (which replace the whole list).
    defaulted_fields: list[str]
    # Is the request clear, what is ambiguous, the questions and their defaults.
    # Written by: assess. Read by route_after_assess to pause or skip.
    clarity: ClarityAssessment
    # Every question asked and answer given, appended across rounds. Written by: ask_user.
    qa_log: Annotated[list[QA], operator.add]
    # Clarify rounds used, capped at MAX_CLARIFY_ROUNDS. Written by: ask_user.
    clarify_rounds: int
    # Title variants, location, country, dates, targets and broaden level.
    # Written by: plan, review_plan (user edits) and broaden.
    search_plan: SearchPlan
    # The tool-calling conversation for the fetch step only. add_messages appends and
    # matches tool results to their calls. Written by: search_agent and the ToolNode.
    messages: Annotated[list[AnyMessage], add_messages]
    # Clean, relevant postings with stable ids; dedupe_postings merges new ones without
    # repeats. Written by: collect.
    postings: Annotated[list[Posting], dedupe_postings]
    # 0 for the first search; 1 and 2 are the broadening retries, never more.
    # Written by: broaden. Read by route_after_coverage.
    fetch_attempt: int
    # search_jobs tool calls made this run (each fetches at most one page), checked
    # against MAX_API_CALLS_PER_RUN. Written by: collect.
    api_calls: int
    # Raw postings the tool returned, before the relevance filter and dedupe; the run
    # notes report it next to the relevant count. Written by: collect.
    fetched_count: int
    # Every fetched posting that is not analysed, with the reason: an off-target title
    # or a duplicate (collect), or judged off-target by the batch model (aggregate).
    # fetched_count == analysed postings + len(filtered_out). Read by: the web UI.
    filtered_out: Annotated[list[FilteredPosting], operator.add]
    # API and LLM failures, appended by any node, shown in the run notes.
    errors: Annotated[list[str], operator.add]
    # Why fetching stopped for good: "" (it did not), "auth" (keys rejected), "config"
    # (keys missing), "budget" (call cap used), or "unsupported_country". Broadening
    # cannot fix any of these, so route_after_coverage reads it.
    # Written by: intake (reset), plan, search_agent, collect.
    search_stopped: str
    # Result of the "enough postings?" check. Written by: coverage.
    coverage_ok: bool
    # Per-batch skill extraction; operator.add merges the parallel Send branches.
    # Written by: analyse_batch.
    batch_results: Annotated[list[BatchAnalysis], operator.add]
    # Demand, pay and skill numbers computed in Python, with posting ids.
    # Written by: aggregate.
    stats: MarketStats
    # The final structured output. Written by: write_brief.
    brief: MarketBrief
    # Every default the agent chose, appended by any node, shown in the run notes.
    assumptions: Annotated[list[str], operator.add]


def _schema_models() -> list[type[BaseModel]]:
    """Every Pydantic model defined in scout.schemas."""
    return [
        obj
        for _, obj in inspect.getmembers(schemas, inspect.isclass)
        if issubclass(obj, BaseModel) and obj.__module__ == schemas.__name__
    ]


# Our own types that the checkpointer may restore. LangGraph warns about (and will later
# block) restoring unregistered types, which would break pause and resume. Pass this to
# JsonPlusSerializer(allowed_msgpack_modules=...) when compiling the graph.
CHECKPOINT_ALLOWLIST: tuple[tuple[str, str], ...] = tuple(
    (model.__module__, model.__name__) for model in _schema_models()
)
