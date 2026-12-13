"""Aggregate node: merge batch results and compute market statistics in Python.

The LLM's part ends with the batch results (skills and relevance per posting id). Every
count, share and percentile is computed here, and each keeps the posting ids behind it.
"""

from __future__ import annotations

from datetime import UTC, datetime

from scout.analysis.demand import (
    employer_counts,
    recency_shares,
    remote_postings,
    share_older_than,
)
from scout.analysis.salary import salary_stats
from scout.analysis.skills import count_skills
from scout.config import STALE_DAYS
from scout.schemas import FilteredPosting, MarketStats, PostingAnalysis
from scout.state import ScoutState
from scout.tools.adzuna import currency_for


def _plural(n: int) -> str:
    return f"{n} posting" if n == 1 else f"{n} postings"


def _pronoun(n: int) -> str:
    return "it is" if n == 1 else "they are"


def aggregate(state: ScoutState) -> dict:
    postings = state.get("postings") or []
    answers: dict[str, PostingAnalysis] = {
        result.posting_id: result
        for batch in state.get("batch_results") or []
        for result in batch.results
    }
    dropped = [p for p in postings if p.id in answers and not answers[p.id].relevant]
    relevant = [p for p in postings if p.id not in answers or answers[p.id].relevant]
    unanswered = sum(1 for p in relevant if p.id not in answers)

    notes: list[str] = []
    if dropped:
        notes.append(
            f"The batch model judged {_plural(len(dropped))} not to be this role; "
            f"{_pronoun(len(dropped))} left out of the analysis."
        )
    if unanswered:
        notes.append(
            f"The batch model did not return {_plural(unanswered)}; "
            f"{_pronoun(unanswered)} kept, "
            "with no skills read from them."
        )

    plan = state.get("search_plan")
    request = state.get("request")
    source = currency_for(plan.country_code if plan else None) or (
        request.currency if request else None
    )
    salary = None
    if source:
        result = salary_stats(relevant, source, request.currency if request else None)
        salary = result.stats
        notes += result.notes

    now = datetime.now(UTC)
    recency = recency_shares(relevant, now)
    distinct, top = employer_counts(relevant)
    skills = count_skills(
        {p.id: answers[p.id].skills if p.id in answers else [] for p in relevant},
        total=len(relevant),
    )
    remote = remote_postings(relevant)
    stats = MarketStats(
        relevant_postings=len(relevant),
        posting_ids=[p.id for p in relevant],
        share_last_7_days=recency.last_7_days,
        share_last_14_days=recency.last_14_days,
        share_last_30_days=recency.last_30_days,
        share_older_than_30_days=recency.older_than_30_days,
        share_stale=share_older_than(relevant, now, STALE_DAYS),
        distinct_employers=distinct,
        top_employers=top,
        salary=salary,
        skills=skills,
        remote_posting_ids=remote,
        remote_share=len(remote) / len(relevant) if relevant else 0.0,
    )
    filtered = [
        FilteredPosting(
            posting=p,
            reason="model_off_target",
            detail="The batch model read the posting and judged it a different role.",
        )
        for p in dropped
    ]
    return {"stats": stats, "assumptions": notes, "filtered_out": filtered}
