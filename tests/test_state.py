"""State reducers, and the state working inside a checkpointed LangGraph graph."""

from __future__ import annotations

import logging
from datetime import datetime

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from scout.schemas import Posting
from scout.state import CHECKPOINT_ALLOWLIST, ScoutState, dedupe_postings


def posting(
    pid: str,
    title: str = "Data Analyst",
    company: str | None = "Acme Corp",
    location: str | None = "Bangalore",
) -> Posting:
    return Posting(
        id=pid, title=title, company=company, location=location, created=datetime(2026, 12, 1)
    )


def ids(postings: list[Posting]) -> list[str]:
    return [p.id for p in postings]


def test_dedupe_merges_same_id() -> None:
    merged = dedupe_postings([posting("1"), posting("2", company="Beta")], [posting("2")])
    assert ids(merged) == ["1", "2"]


def test_dedupe_merges_same_job_under_different_ids() -> None:
    """Case, punctuation and extra spaces do not make a different job."""
    original = posting("1", title="Data Analyst", company="Acme Corp.", location="Bangalore")
    repost = posting("9", title="data  analyst", company="ACME corp", location="bangalore ")
    assert ids(dedupe_postings([original], [repost])) == ["1"]


def test_dedupe_keeps_first_copy_and_order() -> None:
    left = [posting("1", company="A"), posting("2", company="B")]
    right = [posting("3", company="C"), posting("2", company="B"), posting("4", company="D")]
    assert ids(dedupe_postings(left, right)) == ["1", "2", "3", "4"]


def test_dedupe_removes_repeats_within_one_update() -> None:
    assert ids(dedupe_postings([], [posting("1"), posting("1")])) == ["1"]


def test_dedupe_keeps_different_jobs() -> None:
    merged = dedupe_postings(
        [posting("1")], [posting("2", location="Pune"), posting("3", title="Data Engineer")]
    )
    assert ids(merged) == ["1", "2", "3"]


def test_dedupe_does_not_merge_bare_titles() -> None:
    """With no company and no location, a title alone is too common to prove a repeat."""
    bare = [posting("1", company=None, location=None), posting("2", company=None, location=None)]
    assert ids(dedupe_postings([], bare)) == ["1", "2"]


def test_dedupe_handles_empty_start() -> None:
    assert ids(dedupe_postings(None, [posting("1")])) == ["1"]
    assert dedupe_postings(None, None) == []


def test_checkpoint_allowlist_covers_state_models() -> None:
    names = {name for _, name in CHECKPOINT_ALLOWLIST}
    assert {"Posting", "HiringRequest", "MarketBrief", "SearchPlan", "QA"} <= names


def test_state_reducers_and_checkpoint_in_a_real_graph(caplog: pytest.LogCaptureFixture) -> None:
    """Two nodes write overlapping updates; reducers merge them and the checkpoint
    restores our own types without LangGraph's unregistered-type warning."""

    def first(state: ScoutState) -> dict:
        return {"postings": [posting("1"), posting("2", company="B")], "errors": ["e1"]}

    def second(state: ScoutState) -> dict:
        return {"postings": [posting("2", company="B"), posting("3", company="C")]}

    builder = StateGraph(ScoutState)
    builder.add_node("first", first)
    builder.add_node("second", second)
    builder.add_edge(START, "first")
    builder.add_edge("first", "second")
    builder.add_edge("second", END)
    serde = JsonPlusSerializer(allowed_msgpack_modules=CHECKPOINT_ALLOWLIST)
    graph = builder.compile(checkpointer=MemorySaver(serde=serde))
    config = {"configurable": {"thread_id": "test-thread"}}

    with caplog.at_level(logging.WARNING):
        graph.invoke({"errors": ["e0"]}, config)
        restored = graph.get_state(config).values

    assert ids(restored["postings"]) == ["1", "2", "3"]
    assert all(isinstance(p, Posting) for p in restored["postings"])
    assert restored["errors"] == ["e0", "e1"]
    assert "unregistered type" not in caplog.text
