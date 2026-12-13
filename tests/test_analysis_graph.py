"""Batching with Send, the analyse_batch node and the aggregate node.

The batch LLM is faked; everything else is the real code. Large inputs are built inside
the tests by copying the recorded Bangalore postings under new ids.
"""

from __future__ import annotations

import json
import uuid
from collections import Counter
from pathlib import Path

import pytest
from fakes import PATCHED, FakeLLM
from langgraph.types import Send

from scout import cli, llm_calls
from scout.analysis.skills import canonical
from scout.config import BATCH_SIZE, DESCRIPTION_MAX_CHARS, validate_env
from scout.graph import build_graph, route_to_batches
from scout.nodes.aggregate import aggregate
from scout.nodes.analyse_batch import analyse_batch
from scout.schemas import BatchAnalysis, HiringRequest, Posting, PostingAnalysis, SearchPlan
from scout.tools.adzuna import normalise

FIXTURES = Path(__file__).parent / "fixtures"
REQUEST = HiringRequest(
    role="Data Analyst", location="Bangalore", country_code="in", currency="INR"
)
PLAN = SearchPlan(
    title_variants=["data analyst"],
    where="Bangalore",
    country_code="in",
    max_days_old=30,
    target_postings=80,
    min_relevant=30,
)


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeLLM:
    llm = FakeLLM()
    for name in PATCHED:
        monkeypatch.setattr(llm_calls, name, getattr(llm, name))
    return llm


def recorded() -> list[Posting]:
    raw = json.loads((FIXTURES / "adzuna_in_data_analyst_bangalore.json").read_text("utf-8"))
    return [normalise(item) for item in raw["results"]]


def many(n: int) -> list[Posting]:
    """n distinct postings: recorded ones copied with new ids and employers, so the dedupe
    reducer keeps every copy."""
    base = recorded()
    return [
        base[i % len(base)].model_copy(
            update={"id": f"copy-{i}", "company": f"{base[i % len(base)].company} {i}"}
        )
        for i in range(n)
    ]


def state_with(postings: list[Posting]) -> dict:
    return {"postings": postings, "request": REQUEST, "search_plan": PLAN, "coverage_ok": True}


# --- route_to_batches ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("n", "sizes"),
    [
        (1, [1]),
        (200, [200]),  # Up to the threshold, one batch.
        (201, [50, 50, 50, 50, 1]),
        (450, [50] * 9),
    ],
)
def test_route_to_batches_splits_above_the_threshold(n: int, sizes: list[int]) -> None:
    sends = route_to_batches(state_with(many(n)))
    assert all(isinstance(send, Send) and send.node == "analyse_batch" for send in sends)
    assert [len(send.arg["items"]) for send in sends] == sizes
    assert [send.arg["batch_index"] for send in sends] == list(range(1, len(sizes) + 1))
    assert all(send.arg["batch_count"] == len(sizes) for send in sends)
    assert BATCH_SIZE == 50


def test_batches_carry_only_id_title_and_a_trimmed_description() -> None:
    long = recorded()[0].model_copy(update={"description": "word " * 1_000})
    item = route_to_batches(state_with([long]))[0].arg["items"][0]
    assert set(item) == {"id", "title", "description"}
    assert len(item["description"]) <= DESCRIPTION_MAX_CHARS


def test_no_postings_skips_the_batches() -> None:
    assert route_to_batches(state_with([])) == "aggregate"


# --- The fan-out through the real graph ---------------------------------------------------


def run_from_coverage(postings: list[Posting], max_concurrency: int = 2) -> dict:
    """Put the graph in the state it has right after coverage, then let it run on."""
    graph = build_graph()
    config = {"configurable": {"thread_id": uuid.uuid4().hex}, "max_concurrency": max_concurrency}
    graph.update_state(config, state_with(postings), as_node="coverage")
    graph.invoke(None, config)
    return graph.get_state(config).values


def test_450_postings_run_as_9_parallel_batches_and_merge(fake: FakeLLM) -> None:
    values = run_from_coverage(many(450), max_concurrency=2)
    assert fake.calls["analyse_batch"] == 9
    assert fake.batch_sizes == [50] * 9
    assert fake.max_parallel == 2  # Parallel, but never above LLM_MAX_CONCURRENCY.

    batches = values["batch_results"]
    stats = values["stats"]
    assert len(batches) == 9
    assert stats.relevant_postings == sum(len(b.results) for b in batches) == 450

    # Merged skill counts equal the sum over the batches (each skill once per posting).
    expected: Counter[str] = Counter()
    for batch in batches:
        for result in batch.results:
            expected.update({canonical(skill) for skill in result.skills})
    assert {s.skill: s.count for s in stats.skills} == dict(expected)


def test_small_runs_use_one_batch(fake: FakeLLM) -> None:
    postings = recorded()
    values = run_from_coverage(postings)
    assert fake.calls["analyse_batch"] == 1
    stats = values["stats"]
    # The dedupe reducer merges recorded postings with the same title, company and place.
    unique = {p.id for p in values["postings"]}
    assert 0 < len(unique) <= len(postings)
    assert stats.relevant_postings == len(unique)
    assert set(stats.posting_ids) == unique
    for employer in stats.top_employers:  # Every number traces back to posting ids.
        assert set(employer.posting_ids) <= unique and len(employer.posting_ids) == employer.count


def test_zero_postings_give_empty_stats_without_error(fake: FakeLLM) -> None:
    values = run_from_coverage([])
    stats = values["stats"]
    assert fake.calls["analyse_batch"] == 0
    assert stats.relevant_postings == 0
    assert stats.salary is None and stats.skills == [] and stats.top_employers == []
    assert not values.get("errors")


# --- analyse_batch and aggregate on their own ---------------------------------------------


def test_model_answers_are_checked_against_the_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    postings = recorded()[:5]
    ids = [p.id for p in postings]

    def answer(role: str, items: list[dict]) -> BatchAnalysis:
        return BatchAnalysis(
            results=[
                PostingAnalysis(posting_id=ids[0], skills=["SQL"], relevant=False),
                # ids[1] is missing from the answer.
                PostingAnalysis(posting_id=ids[2], skills=["Postgres", "SQL"], relevant=True),
                PostingAnalysis(posting_id=ids[2], skills=["Excel"], relevant=True),  # Repeat.
                PostingAnalysis(posting_id=ids[3], skills=["PowerBI"], relevant=True),
                PostingAnalysis(posting_id=ids[4], skills=[], relevant=True),
                PostingAnalysis(posting_id="invented-123", skills=["Python"], relevant=True),
            ]
        )

    monkeypatch.setattr(llm_calls, "analyse_batch", answer)
    send = route_to_batches(state_with(postings))[0]
    update = analyse_batch(send.arg)
    returned = [r.posting_id for r in update["batch_results"][0].results]
    assert "invented-123" not in returned
    assert returned.count(ids[2]) == 1

    result = aggregate({**state_with(postings), "batch_results": update["batch_results"]})
    stats = result["stats"]
    assert ids[0] not in stats.posting_ids  # Marked not this role: dropped.
    assert ids[1] in stats.posting_ids  # Not answered: kept, with no skills.
    assert stats.relevant_postings == 4
    assert {s.skill for s in stats.skills} == {"PostgreSQL", "SQL", "Power BI"}
    notes = " ".join(result["assumptions"])
    assert "1 posting" in notes and "not" in notes


def test_a_failed_batch_falls_back_to_keywords(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(role: str, items: list[dict]) -> BatchAnalysis:
        raise RuntimeError("model down")

    monkeypatch.setattr(llm_calls, "analyse_batch", broken)
    posting = recorded()[0].model_copy(update={"description": "You will use SQL and Power BI."})
    update = analyse_batch(route_to_batches(state_with([posting]))[0].arg)
    (result,) = update["batch_results"][0].results
    assert result.relevant is True
    assert {"SQL", "Power BI"} <= set(result.skills)
    assert any(e.startswith("analyse_batch:") and "keyword" in e for e in update["errors"])


def test_aggregate_logs_the_currency_conversion() -> None:
    postings = recorded()
    usd = REQUEST.model_copy(update={"currency": "USD"})
    batches = [
        BatchAnalysis(
            results=[PostingAnalysis(posting_id=p.id, skills=[], relevant=True) for p in postings]
        )
    ]
    result = aggregate({**state_with(postings), "request": usd, "batch_results": batches})
    assert result["stats"].salary.currency == "USD"
    assert any("INR" in a and "USD" in a for a in result["assumptions"])


def test_a_posting_the_model_rejects_is_listed_as_filtered_out() -> None:
    postings = recorded()
    rejected = postings[0].id
    batches = [
        BatchAnalysis(
            results=[
                PostingAnalysis(posting_id=p.id, skills=[], relevant=p.id != rejected)
                for p in postings
            ]
        )
    ]
    result = aggregate({**state_with(postings), "batch_results": batches})
    assert [f.posting.id for f in result["filtered_out"]] == [rejected]
    assert result["filtered_out"][0].reason == "model_off_target"
    assert result["stats"].relevant_postings == len(postings) - 1


# --- The CLI passes the concurrency limit -------------------------------------------------


def test_cli_run_config_sets_max_concurrency() -> None:
    settings = validate_env(
        {
            "ADZUNA_APP_ID": "id",
            "ADZUNA_APP_KEY": "key",
            "GOOGLE_API_KEY": "g",
            "LLM_MAX_CONCURRENCY": "3",
        }
    )
    config = cli.run_config("thread-1", settings, client=None, auto_approve=True)
    assert config["max_concurrency"] == 3
    assert config["configurable"]["thread_id"] == "thread-1"
    assert config["configurable"]["max_api_calls"] == settings.max_api_calls_per_run
