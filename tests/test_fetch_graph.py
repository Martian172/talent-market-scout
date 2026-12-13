"""Tool-calling fetch, coverage and broaden, run through the real graph.

The model is a scripted fake that emits tool calls; search_jobs is the real tool with a
real AdzunaClient, and respx serves the recorded Adzuna responses instead of the network.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import httpx
import pytest
import respx
from fakes import PATCHED, STOP, CountingIterator, FakeLLM, FakeToolModel, tool_call
from langchain_core.messages import AIMessage

from scout import llm_calls
from scout.graph import build_graph, route_after_coverage, route_after_search
from scout.nodes.broaden import broaden, wider_location, without_seniority
from scout.nodes.collect import is_relevant
from scout.schemas import HiringRequest, SearchPlan
from scout.state import dedupe_postings, first_copy
from scout.tools.adzuna import AdzunaClient, normalise

FIXTURES = Path(__file__).parent / "fixtures"
SEARCH = r"https://api.adzuna.com/v1/api/jobs/in/search/\d+"
CLEAR = "Data Analyst, Bangalore"


@pytest.fixture
def bangalore() -> dict:
    path = FIXTURES / "adzuna_in_data_analyst_bangalore.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeLLM:
    llm = FakeLLM()
    for name in PATCHED:
        if name != "search_step":  # The real search_step runs, with a fake model inside.
            monkeypatch.setattr(llm_calls, name, getattr(llm, name))
    return llm


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch):
    """Install a scripted tool-calling model; returns the iterator to count turns."""

    def install(*replies: AIMessage) -> CountingIterator:
        feed = CountingIterator(list(replies))
        model = FakeToolModel(messages=feed)
        monkeypatch.setattr(llm_calls, "tool_model", lambda tools: model.bind_tools(tools))
        return feed

    return install


@pytest.fixture
def api():
    with respx.mock(assert_all_called=False) as mock:
        yield mock


def run(tmp_path: Path, max_calls: int = 20) -> tuple:
    """Run the clear request end to end (plan auto-approved) with a per-run client."""
    client = AdzunaClient(
        "test-app-id-77", "test-secret-key-99", cache_dir=tmp_path / "cache", sleep=lambda _: None
    )
    config = {
        "configurable": {
            "thread_id": uuid.uuid4().hex,
            "auto_approve_plan": True,
            "adzuna_client": client,
            "max_api_calls": max_calls,
        }
    }
    graph = build_graph()
    result = graph.invoke({"raw_request": CLEAR}, config)
    return result, graph, config


def calls(*titles: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[tool_call(t) for t in titles])


def unique_relevant(page: dict, variants: list[str]) -> int:
    postings = [normalise(raw) for raw in page["results"]]
    return len(dedupe_postings([], [p for p in postings if is_relevant(p.title, variants)]))


# --- The fetch loop through the graph --------------------------------------------------


def test_enough_postings_goes_straight_on(fake, script, api, bangalore, tmp_path) -> None:
    route = api.get(url__regex=SEARCH).respond(200, json=bangalore)
    feed = script(calls("data analyst"), STOP)
    result, graph, config = run(tmp_path)

    assert result["coverage_ok"] is True
    assert result["fetch_attempt"] == 0
    assert fake.calls["broader_titles"] == 0
    assert len(result["postings"]) == unique_relevant(bangalore, ["data analyst"])
    assert result["fetched_count"] == len(bangalore["results"])
    assert result["api_calls"] == 1 and route.call_count == 1
    assert feed.used == 2  # One turn with the call, one turn to stop.
    assert graph.get_state(config).next == ()


def test_too_few_triggers_exactly_two_broadens_then_continues(
    fake, script, api, bangalore, tmp_path
) -> None:
    small = {**bangalore, "results": bangalore["results"][:5], "count": 5}
    api.get(url__regex=SEARCH).respond(200, json=small)
    script(calls("data analyst"), STOP, calls("data analyst"), STOP, calls("data analyst"), STOP)
    result, _, _ = run(tmp_path)

    assert result["fetch_attempt"] == 2
    assert result["coverage_ok"] is False
    assert fake.calls["broader_titles"] == 1  # Only retry 1 asks for broader titles.
    assert result["search_plan"].max_days_old == 60
    assert result["search_plan"].where == "Karnataka"  # Retry 2: Bangalore -> state.
    assert any(a.startswith("Retry 1:") for a in result["assumptions"])
    assert any(a.startswith("Retry 2:") for a in result["assumptions"])
    assert any("after 2 retries" in a for a in result["assumptions"])
    assert 0 < len(result["postings"]) < 30


def test_zero_postings_ends_after_two_retries_without_crashing(fake, script, api, tmp_path) -> None:
    api.get(url__regex=SEARCH).respond(200, json={"results": [], "count": 0})
    script(calls("data analyst"), STOP, calls("data analyst"), STOP, calls("data analyst"), STOP)
    result, graph, config = run(tmp_path)

    assert result["fetch_attempt"] == 2
    assert result["postings"] == []
    assert result["coverage_ok"] is False
    assert any("Continued with 0 postings after 2 retries" in a for a in result["assumptions"])
    assert graph.get_state(config).next == ()


def test_429_recovers(fake, script, api, bangalore, tmp_path) -> None:
    route = api.get(url__regex=SEARCH)
    route.side_effect = [httpx.Response(429), httpx.Response(200, json=bangalore)]
    script(calls("data analyst"), STOP)
    result, _, _ = run(tmp_path)

    assert route.call_count == 2
    assert result["coverage_ok"] is True
    assert not [e for e in result.get("errors", []) if e.startswith("search_jobs")]


def test_401_stops_early_and_records_the_error(fake, script, api, tmp_path) -> None:
    route = api.get(url__regex=SEARCH).respond(401)
    feed = script(calls("data analyst"), calls("data analyst"), STOP)
    result, _, _ = run(tmp_path)

    assert route.call_count == 1  # No HTTP retry on a bad key.
    assert feed.used == 1  # The model is not asked again after "Stop searching".
    assert result["fetch_attempt"] == 0  # No broadening: it cannot fix a bad key.
    assert fake.calls["broader_titles"] == 0
    assert any("rejected the API keys" in e for e in result["errors"])
    assert any("jobs API error" in a for a in result["assumptions"])


def test_duplicates_across_title_variants_are_counted_once(
    fake, script, api, bangalore, tmp_path
) -> None:
    api.get(url__regex=SEARCH).respond(200, json=bangalore)  # Same postings for both.
    script(calls("data analyst", "business data analyst"), STOP)
    result, _, _ = run(tmp_path)

    assert result["fetched_count"] == 2 * len(bangalore["results"])
    assert len(result["postings"]) == unique_relevant(bangalore, ["data analyst"])
    assert len({p.id for p in result["postings"]}) == len(result["postings"])


def test_every_fetched_posting_is_kept_or_listed_with_a_reason(
    fake, script, api, bangalore, tmp_path
) -> None:
    """fetched = kept + filtered out, so the gap the run notes show can be explained
    posting by posting. Both searches return the same page: one copy of each relevant
    posting is kept, the second copy is a duplicate, off-target titles are listed too."""
    api.get(url__regex=SEARCH).respond(200, json=bangalore)
    script(calls("data analyst", "business data analyst"), STOP)
    result, _, _ = run(tmp_path)

    filtered = result["filtered_out"]
    assert result["fetched_count"] == len(result["postings"]) + len(filtered)
    reasons = {f.reason for f in filtered}
    assert reasons <= {"off_target_title", "duplicate"}
    duplicates = [f for f in filtered if f.reason == "duplicate"]
    # At least the second copy of each kept posting; the recorded page also lists a few
    # jobs twice under different ids. Every one must repeat a posting that was kept.
    assert len(duplicates) >= len(result["postings"])
    assert all(first_copy(result["postings"], f.posting) is not None for f in duplicates)
    kept = {p.id for p in result["postings"]}
    assert all(f.posting.id not in kept or f.reason == "duplicate" for f in filtered)
    off_target = [f for f in filtered if f.reason == "off_target_title"]
    assert all(not is_relevant(f.posting.title, ["data analyst"]) for f in off_target)
    assert all(f.detail for f in filtered)


def test_calls_beyond_the_budget_are_trimmed(fake, script, api, bangalore, tmp_path) -> None:
    small = {**bangalore, "results": bangalore["results"][:3], "count": 3}
    route = api.get(url__regex=SEARCH).respond(200, json=small)
    many = AIMessage(
        content="", tool_calls=[tool_call("data analyst", page=n) for n in range(1, 6)]
    )
    script(many, STOP)
    result, _, _ = run(tmp_path, max_calls=2)

    assert route.call_count == 2 and result["api_calls"] == 2
    assert any("only 2 calls were left" in e for e in result["errors"])
    assert result["fetch_attempt"] == 0  # No budget left, so no broadening.


def test_plan_values_override_what_the_model_sends(fake, script, api, bangalore, tmp_path) -> None:
    route = api.get(url__regex=r"https://api\.adzuna\.com/.*").respond(200, json=bangalore)
    drifting = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "search_jobs",
                "args": {"title": "data analyst", "country_code": "us", "location": "Mars"},
                "id": "c1",
                "type": "tool_call",
            }
        ],
    )
    script(drifting, STOP)
    run(tmp_path)
    request = route.calls.last.request
    assert "/jobs/in/" in request.url.path
    assert request.url.params["where"] == "Bangalore"


def test_model_failure_falls_back_to_one_search_per_title(
    fake, api, bangalore, tmp_path, monkeypatch
) -> None:
    def broken(tools):
        raise RuntimeError("model down")

    monkeypatch.setattr(llm_calls, "tool_model", broken)
    route = api.get(url__regex=SEARCH).respond(200, json=bangalore)
    result, _, _ = run(tmp_path)

    assert route.call_count == 1  # The fake plan has one title variant.
    assert result["coverage_ok"] is True
    assert any(e.startswith("search_agent: the model failed") for e in result["errors"])


def test_a_model_failure_mid_search_searches_the_unsearched_titles(
    fake, api, bangalore, tmp_path, monkeypatch
) -> None:
    """Rate-limited after its first turn: the agent still covers the other title
    variants, once each, instead of stopping with one search."""
    monkeypatch.setattr(
        fake,
        "make_plan",
        lambda request: llm_calls.plan_from(
            request, ["data analyst", "data analytics", "business data analyst"], "Bangalore"
        ),
    )
    monkeypatch.setattr(llm_calls, "make_plan", fake.make_plan)
    replies = iter([calls("data analyst")])

    def step(system_prompt, messages, tools):
        try:
            return next(replies)
        except StopIteration:
            raise RuntimeError("429 rate limited") from None

    monkeypatch.setattr(llm_calls, "search_step", step)
    route = api.get(url__regex=SEARCH).respond(200, json=bangalore)
    result, _, _ = run(tmp_path)

    titles = [call.request.url.params["what"] for call in route.calls]
    assert titles.count("data analyst") == 1  # Never repeated.
    assert {"data analytics", "business data analyst"} <= set(titles)
    assert any("not yet searched" in e for e in result["errors"])
    assert result["brief"] is not None


# --- Pieces on their own ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("title", "relevant"),
    [
        ("Data Analyst", True),
        ("Senior Data Analyst - SQL", True),
        ("Data Analysts (Contract)", True),
        ("Analyst", False),  # token_set_ratio alone would score this 100.
        ("Business Analyst", False),
        ("Data Entry Operator", False),
        ("Data Analytics Intern", False),
        ("Lead Data Engineer", False),
    ],
)
def test_is_relevant(title: str, relevant: bool) -> None:
    assert is_relevant(title, ["data analyst"]) is relevant


@pytest.mark.parametrize(
    ("where", "wider"),
    [
        ("Austin", "Texas"),
        ("Austin, Texas", "Texas"),
        ("Bangalore", "Karnataka"),
        ("Texas", None),
        ("Karnataka", None),
        ("Smallville", None),
        (None, None),
    ],
)
def test_wider_location(where: str | None, wider: str | None) -> None:
    assert wider_location(where) == wider


def test_without_seniority() -> None:
    assert without_seniority("senior data analyst") == "data analyst"
    assert without_seniority("Sr. Software Engineer") == "Software Engineer"
    assert without_seniority("lead") == "lead"  # Never empty.


def _plan(**changes) -> SearchPlan:
    base = dict(
        title_variants=["senior data analyst"],
        where="Bangalore",
        country_code="in",
        max_days_old=30,
        target_postings=80,
        min_relevant=30,
        seniority="senior",
    )
    return SearchPlan(**{**base, **changes})


def test_broaden_retry_one_adds_titles_and_days(fake) -> None:
    state = {"search_plan": _plan(), "fetch_attempt": 0, "request": HiringRequest(role="x")}
    update = broaden(state)
    plan = update["search_plan"]
    assert update["fetch_attempt"] == 1 and plan.broaden_level == 1
    assert plan.max_days_old == 60
    assert len(plan.title_variants) == 2 and plan.title_variants[0] == "senior data analyst"
    assert plan.where == "Bangalore" and plan.seniority == "senior"  # Unchanged until retry 2.
    assert update["messages"][0].id == "__remove_all__"


def test_broaden_retry_two_widens_place_and_drops_seniority(fake) -> None:
    state = {"search_plan": _plan(), "fetch_attempt": 1, "request": HiringRequest(role="x")}
    plan = broaden(state)["search_plan"]
    assert plan.where == "Karnataka"
    assert plan.seniority is None
    assert plan.title_variants == ["data analyst"]
    assert plan.broaden_level == 2


def test_route_after_coverage() -> None:
    plan = _plan()
    assert route_after_coverage({"search_plan": plan, "coverage_ok": True}) == "analyse"
    assert route_after_coverage({"search_plan": plan, "fetch_attempt": 0}) == "broaden"
    assert route_after_coverage({"search_plan": plan, "fetch_attempt": 1}) == "broaden"
    assert route_after_coverage({"search_plan": plan, "fetch_attempt": 2}) == "analyse"
    blocked = {"search_plan": plan, "fetch_attempt": 0, "search_stopped": "auth"}
    assert route_after_coverage(blocked) == "analyse"
    # Routing reads the typed field, never error text.
    worded = {"search_plan": plan, "fetch_attempt": 0, "errors": ["x Stop searching."]}
    assert route_after_coverage(worded) == "broaden"
    assert route_after_coverage({"search_plan": None}) == "analyse"


def test_route_after_search() -> None:
    assert route_after_search({"messages": []}) == "coverage"
    assert route_after_search({"messages": [calls("data analyst")]}) == "tools"
    assert route_after_search({"messages": [STOP]}) == "coverage"
