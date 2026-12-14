"""Analyse-batch node: extract skills and relevance for one batch of postings.

It runs once per Send from route_to_batches, possibly several at a time, and returns a
one-item list that the operator.add reducer on batch_results appends.
"""

from __future__ import annotations

from typing import TypedDict

from scout import llm_calls
from scout.analysis.skills import keyword_skills
from scout.llm import describe_error
from scout.schemas import BatchAnalysis, PostingAnalysis


class BatchItem(TypedDict):
    """What the model sees of one posting: nothing it does not need."""

    id: str
    title: str
    description: str


class BatchInput(TypedDict):
    """The payload of one Send: this node's own input, separate from ScoutState."""

    batch_index: int  # 1-based, for messages.
    batch_count: int
    role: str
    items: list[BatchItem]


def checked(answer: BatchAnalysis, items: list[BatchItem]) -> BatchAnalysis:
    """Keep only answers for ids in this batch, once each: a model can echo an id twice
    or invent one, and an invented id must never reach the counts."""
    allowed = {item["id"] for item in items}
    seen: set[str] = set()
    results: list[PostingAnalysis] = []
    for result in answer.results:
        if result.posting_id in allowed and result.posting_id not in seen:
            seen.add(result.posting_id)
            results.append(result)
    return BatchAnalysis(results=results)


def keyword_fallback(items: list[BatchItem]) -> BatchAnalysis:
    """Without the model, trust the title filter for relevance and match known skills."""
    return BatchAnalysis(
        results=[
            PostingAnalysis(
                posting_id=item["id"],
                skills=keyword_skills(f"{item['title']} {item['description']}"),
                relevant=True,
            )
            for item in items
        ]
    )


def analyse_batch(batch: BatchInput) -> dict:
    items = batch["items"]
    try:
        answer = checked(llm_calls.analyse_batch(batch["role"], items), items)
    except Exception as exc:  # The run continues with keyword skills; the brief says so.
        return {
            "batch_results": [keyword_fallback(items)],
            "errors": [
                f"analyse_batch: batch {batch['batch_index']} of {batch['batch_count']} "
                f"failed ({describe_error(exc)}); used keyword matching for its skills."
            ],
        }
    return {"batch_results": [answer]}
