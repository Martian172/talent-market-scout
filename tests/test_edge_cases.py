"""Every row of the plan's edge-case table, run through the real graph to the end.

Each test reproduces one edge case and checks that the run finishes with a valid
MarketBrief (it survives a JSON round trip and renders to Markdown), plus what that
case must show in the brief. LLM calls are faked; the jobs API is the real tool and
client, with respx serving recorded or hand-made responses instead of the network.
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
import respx
from fakes import PATCHED, STOP, CountingIterator, FakeLLM, FakeToolModel, tool_call
from langchain_core.messages import AIMessage
from langgraph.types import Command

from scout import llm_calls
from scout.analysis.demand import remote_postings
from scout.graph import build_graph
from scout.nodes.apply_answers import apply_by_rule
from scout.nodes.assess import rule_findings
from scout.nodes.intake import split_remote
from scout.render import to_markdown
from scout.schemas import (
    BatchAnalysis,
    BriefDraft,
    ClarifyQuestion,
    HiringRequest,
    MarketBrief,
    Posting,
    PostingAnalysis,
    SearchPlan,
)
from scout.tools import adzuna
from scout.tools.adzuna import AdzunaClient, normalise

FIXTURES = Path(__file__).parent / "fixtures"
# The real from_env, saved before conftest blocks it, for the missing-keys test.
REAL_FROM_ENV = AdzunaClient.__dict__["from_env"]
IN_SEARCH = r"https://api.adzuna.com/v1/api/jobs/in/search/\d+"
US_SEARCH = r"https://api.adzuna.com/v1/api/jobs/us/search/\d+"
ANY_SEARCH = r"https://api.adzuna.com/v1/api/jobs/.*"
IN_REQUEST = HiringRequest(
    role="Data Analyst", location="Bangalore", country_code="in", currency="INR"
)
IN_PLAN = SearchPlan(
    title_variants=["data analyst"],
    where="Bangalore",
    country_code="in",
    max_days_old=30,
    target_postings=80,
    min_relevant=30,
)


# --- Harness ------------------------------------------------------------------------------


def page(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


@pytest.fixture
def bangalore() -> dict:
    return page("adzuna_in_data_analyst_bangalore.json")


@pytest.fixture
def austin() -> dict:
    return page("adzuna_us_software_engineer_austin.json")


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeLLM:
    llm = FakeLLM()
    for name in PATCHED:
        if name != "search_step":  # The real search_step runs, with a scripted model.
            monkeypatch.setattr(llm_calls, name, getattr(llm, name))
    return llm


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch):
    """Install a scripted tool-calling model for the search agent."""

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


def calls(*titles: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[tool_call(t) for t in titles])


def three_rounds(*titles: str) -> list[AIMessage]:
    """Search, stop; for the first try and both broadening retries."""
    return [calls(*titles), STOP] * 3


def config_for(tmp_path: Path, client: AdzunaClient | None = "default") -> dict:  # type: ignore[assignment]
    if client == "default":
        client = AdzunaClient(
            "test-app-id-77",
            "test-secret-key-99",
            cache_dir=tmp_path / "cache",
            sleep=lambda _: None,
        )
    return {
        "configurable": {
            "thread_id": uuid.uuid4().hex,
            "auto_approve_plan": True,
            "adzuna_client": client,
            "max_api_calls": 20,
        }
    }


def run(text: str, tmp_path: Path, *answers: list[str], first: dict | None = None, **kw):
    """Run a request; answer each clarify pause with the next answer list. Returns the
    final state, the graph, the config and how many times the run paused."""
    graph = build_graph()
    config = config_for(tmp_path, **kw)
    graph.invoke({"raw_request": text, **(first or {})}, config)
    pauses = 0
    queue = list(answers)
    while graph.get_state(config).next:
        pauses += 1
        graph.invoke(Command(resume={"answers": queue.pop(0)}), config)
    return graph.get_state(config).values, pauses


def analyse(postings: list[Posting], request: HiringRequest, plan: SearchPlan) -> dict:
    """Start the graph after coverage, with these postings, and run to the end."""
    graph = build_graph()
    config = {"configurable": {"thread_id": uuid.uuid4().hex}}
    graph.update_state(
        config,
        {"postings": postings, "request": request, "search_plan": plan, "coverage_ok": True},
        as_node="coverage",
    )
    graph.invoke(None, config)
    return graph.get_state(config).values


def valid_brief(state: dict) -> MarketBrief:
    """The run ended with a brief that is valid JSON and renders, whatever happened."""
    brief = state.get("brief")
    assert isinstance(brief, MarketBrief)
    assert MarketBrief.model_validate_json(brief.model_dump_json()) == brief
    assert to_markdown(brief).startswith("#")
    return brief


def recorded() -> list[Posting]:
    return [normalise(raw) for raw in page("adzuna_in_data_analyst_bangalore.json")["results"]]


def copies(n: int, **fields) -> list[Posting]:
    """n distinct Bangalore postings (new ids and employers), with `fields` set on each."""
    base = recorded()
    now = datetime.now(UTC)
    return [
        base[i % len(base)].model_copy(
            update={
                "id": f"edge-{i}",
                "company": f"Employer {i}",
                "created": now - timedelta(days=i % 20),
                "salary_min": None,
                "salary_max": None,
                "salary_is_predicted": False,
                **fields,
            }
        )
        for i in range(n)
    ]


# --- More than 200 postings ---------------------------------------------------------------


def test_more_than_200_postings(fake) -> None:
    state = analyse(copies(450), IN_REQUEST, IN_PLAN)
    brief = valid_brief(state)
    assert brief.run_notes.postings_analysed == 450
    assert len(fake.batch_sizes) == 9 and max(fake.batch_sizes) <= 50


# --- Few or no postings -------------------------------------------------------------------


def test_niche_role_ends_after_two_retries_with_low_tags(
    fake, script, api, bangalore, tmp_path
) -> None:
    small = {**bangalore, "results": bangalore["results"][:4], "count": 4}
    api.get(url__regex=IN_SEARCH).respond(200, json=small)
    script(*three_rounds("data analyst"))
    state, _ = run("Data Analyst, Bangalore", tmp_path)

    brief = valid_brief(state)
    assert brief.run_notes.retries_used == 2
    assert 0 < brief.run_notes.postings_analysed <= 4
    assert {i.confidence for i in brief.insights} == {"Low"}
    assert any("after 2 retries" in a for a in brief.run_notes.assumptions)


def test_zero_postings_even_after_retries(fake, script, api, bangalore, tmp_path) -> None:
    api.get(url__regex=IN_SEARCH).respond(200, json={**bangalore, "results": [], "count": 0})
    script(*three_rounds("data analyst"))
    state, _ = run("Data Analyst, Bangalore", tmp_path)

    brief = valid_brief(state)
    assert fake.calls["analyse_batch"] == fake.calls["write_brief"] == 0
    assert brief.insights == []
    assert brief.hiring_outlook.label == "Hard to fill"
    assert "broadening the search 2 times" in brief.summary
    assert "wider location" in brief.summary


# --- Vague requests and answers -----------------------------------------------------------


def test_vague_request_pauses_then_ends_with_a_brief(fake, script, api, austin, tmp_path) -> None:
    api.get(url__regex=US_SEARCH).respond(200, json=austin)
    script(calls("software engineer"), STOP)
    state, pauses = run("Engineer, Texas", tmp_path, ["software", "Austin"])

    assert pauses == 1
    brief = valid_brief(state)
    assert brief.role == "Software Engineer" and brief.location == "Austin"
    assert [qa.answer for qa in brief.run_notes.questions_and_answers] == ["software", "Austin"]


def test_clear_request_does_not_pause(fake, script, api, bangalore, tmp_path) -> None:
    api.get(url__regex=IN_SEARCH).respond(200, json=bangalore)
    script(calls("data analyst"), STOP)
    state, pauses = run("Data Analyst, Bangalore", tmp_path)
    assert pauses == 0
    valid_brief(state)


def test_vague_answers_get_one_follow_up_then_defaults(fake, script, api, austin, tmp_path) -> None:
    api.get(url__regex=US_SEARCH).respond(200, json=austin)
    script(*three_rounds("software engineer"))
    state, pauses = run(
        "Engineer, Texas", tmp_path, ["not sure", "not sure"], ["no idea", "not sure"]
    )

    assert pauses == 2  # The question, then one follow-up, then defaults.
    brief = valid_brief(state)
    assert brief.role == "Software Engineer" and brief.location == "Texas"
    defaults = [qa for qa in brief.run_notes.questions_and_answers if qa.used_default]
    assert len(defaults) == 2
    assert sum("used the default" in a for a in brief.run_notes.assumptions) == 2


# --- Salary data --------------------------------------------------------------------------


def test_salary_missing_from_70_percent_of_postings(fake) -> None:
    postings = copies(30)
    for i in range(9):  # 9 of 30 disclose pay: 70% do not.
        postings[i] = postings[i].model_copy(
            update={"salary_min": 1_000_000 + i * 50_000, "salary_max": 1_400_000 + i * 50_000}
        )
    brief = valid_brief(analyse(postings, IN_REQUEST, IN_PLAN))
    stats = analyse(postings, IN_REQUEST, IN_PLAN)["stats"]
    assert stats.salary.disclosure_share == pytest.approx(0.30)
    assert len(stats.salary.posting_ids) == 9
    pay = next(i for i in brief.insights if i.dimension == "compensation")
    assert pay.evidence_count == 9 and pay.confidence == "Low"
    assert brief.recommendations.salary_band is not None


def test_hourly_monthly_and_annual_pay_are_put_on_one_annual_scale(fake) -> None:
    request = HiringRequest(role="Software Engineer", location="Austin", country_code="us")
    plan = IN_PLAN.model_copy(update={"country_code": "us", "where": "Austin"})
    hourly = copies(4, salary_min=48, salary_max=48, description="Paid $48 per hour.")
    monthly = copies(4, salary_min=8_300, salary_max=8_300, description="$8,300 per month.")
    annual = copies(4, salary_min=100_000, salary_max=100_000, description="Salary 100k.")
    postings = [
        p.model_copy(update={"id": f"{kind}-{n}"})
        for kind, group in (("h", hourly), ("m", monthly), ("a", annual))
        for n, p in enumerate(group)
    ]
    brief = valid_brief(analyse(postings, request, plan))
    band = brief.recommendations.salary_band
    assert band.currency == "USD" and band.period == "annual"
    assert 99_000 <= band.low <= band.high <= 100_000  # 48 x 2,080; 8,300 x 12; 100,000.


def test_adzuna_predicted_salaries_are_left_out(fake) -> None:
    postings = copies(25)
    for i in range(25):
        postings[i] = postings[i].model_copy(
            update={
                "salary_min": 1_200_000,
                "salary_max": 1_200_000,
                "salary_is_predicted": i >= 5,  # 20 estimates, 5 real.
            }
        )
    state = analyse(postings, IN_REQUEST, IN_PLAN)
    brief = valid_brief(state)
    assert state["stats"].salary.excluded_predicted == 20
    assert len(state["stats"].salary.posting_ids) == 5
    assert any("Left out 20 predicted salaries" in a for a in brief.run_notes.assumptions)


def test_another_currency_is_converted_and_the_rate_logged(fake) -> None:
    postings = [
        p.model_copy(update={"salary_min": 1_000_000, "salary_max": 1_400_000}) for p in copies(12)
    ]
    request = IN_REQUEST.model_copy(update={"currency": "USD"})
    brief = valid_brief(analyse(postings, request, IN_PLAN))
    assert brief.recommendations.salary_band.currency == "USD"
    assert any("INR" in a and "USD" in a for a in brief.run_notes.assumptions)


# --- Jobs API failures --------------------------------------------------------------------


def test_429_then_success(fake, script, api, bangalore, tmp_path) -> None:
    api.get(url__regex=IN_SEARCH).mock(
        side_effect=[httpx.Response(429), httpx.Response(200, json=bangalore)]
    )
    script(calls("data analyst"), STOP)
    state, _ = run("Data Analyst, Bangalore", tmp_path)
    brief = valid_brief(state)
    assert brief.run_notes.postings_analysed > 0


def test_timeout_then_success(fake, script, api, bangalore, tmp_path) -> None:
    api.get(url__regex=IN_SEARCH).mock(
        side_effect=[httpx.ReadTimeout("slow"), httpx.Response(200, json=bangalore)]
    )
    script(calls("data analyst"), STOP)
    state, _ = run("Data Analyst, Bangalore", tmp_path)
    assert valid_brief(state).run_notes.postings_analysed > 0


def test_persistent_5xx_is_recorded_and_the_run_still_ends(fake, script, api, tmp_path) -> None:
    api.get(url__regex=IN_SEARCH).respond(503)
    script(*three_rounds("data analyst"))
    state, _ = run("Data Analyst, Bangalore", tmp_path)
    brief = valid_brief(state)
    assert any("503" in e for e in brief.run_notes.errors)
    assert brief.hiring_outlook.label == "Hard to fill"


def test_bad_key_stops_at_once_and_says_why(fake, script, api, tmp_path) -> None:
    route = api.get(url__regex=IN_SEARCH).respond(401)
    script(*three_rounds("data analyst"))
    state, _ = run("Data Analyst, Bangalore", tmp_path)
    brief = valid_brief(state)
    assert route.call_count == 1  # No retries, no broadening.
    assert brief.run_notes.retries_used == 0
    assert "rejected the API keys" in brief.summary
    assert "even after broadening" not in brief.summary


def test_missing_keys_stop_at_once_and_say_why(
    fake, script, api, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(adzuna, "_default_client", None)
    monkeypatch.setattr(AdzunaClient, "from_env", REAL_FROM_ENV)  # Real key validation.
    for name in ("ADZUNA_APP_ID", "ADZUNA_APP_KEY"):
        monkeypatch.delenv(name, raising=False)
    route = api.get(url__regex=ANY_SEARCH).respond(200, json={})
    script(*three_rounds("data analyst"))
    state, _ = run("Data Analyst, Bangalore", tmp_path, client=None)
    brief = valid_brief(state)
    assert route.call_count == 0
    assert brief.run_notes.retries_used == 0
    assert "no API keys set" in brief.summary
    assert any("ADZUNA_APP_ID" in e for e in brief.run_notes.errors)  # Names the variable.


# --- Unsupported country ------------------------------------------------------------------


def test_unknown_country_is_asked_then_the_brief_explains_the_gap(
    fake, script, api, tmp_path
) -> None:
    route = api.get(url__regex=ANY_SEARCH).respond(200, json={})
    script(*three_rounds("nurse"))
    state, pauses = run("Nurse, Lagos", tmp_path, ["Lagos, Nigeria"])

    assert pauses == 1
    assert route.call_count == 0
    brief = valid_brief(state)
    assert "no job data" in brief.summary and "gap in the data source" in brief.summary
    assert brief.hiring_outlook.label == "Hard to fill"
    assert "gap in the data source" in brief.hiring_outlook.reason


def test_unsupported_country_kept_after_clarify(fake, script, api, tmp_path) -> None:
    route = api.get(url__regex=ANY_SEARCH).respond(200, json={})
    script(*three_rounds("nurse"))
    nigeria = HiringRequest(role="Nurse", location="Lagos", country_code="ng")
    state, pauses = run("Nurse, Lagos", tmp_path, ["Keep Lagos"], first={"request": nigeria})
    assert pauses == 1 and route.call_count == 0
    brief = valid_brief(state)
    assert "country 'ng'" in brief.summary
    assert state["search_stopped"] == "unsupported_country"


# --- Malformed or failing LLM output ------------------------------------------------------


def test_malformed_brief_output_falls_back_to_a_rule_only_brief(
    fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    def malformed(facts: str, feedback: str | None = None) -> BriefDraft:
        return BriefDraft.model_validate({"summary": "", "job_title": None})

    monkeypatch.setattr(llm_calls, "write_brief", malformed)
    brief = valid_brief(analyse(copies(40), IN_REQUEST, IN_PLAN))
    assert any(
        e.startswith("write_brief: the LLM failed (ValidationError)")
        for e in (brief.run_notes.errors)
    )
    assert brief.summary.startswith("There are 40 relevant")


def test_every_llm_down_still_ends_with_a_brief(
    api, bangalore, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def down(*args, **kwargs):
        raise RuntimeError("model unavailable")

    for name in PATCHED:
        monkeypatch.setattr(llm_calls, name, down)
    api.get(url__regex=IN_SEARCH).respond(200, json=bangalore)
    state, pauses = run("Data Analyst, Bangalore", tmp_path)

    assert pauses == 0
    brief = valid_brief(state)
    assert brief.run_notes.postings_analysed > 0
    failed = {e.split(":")[0] for e in brief.run_notes.errors}
    assert {"intake", "assess", "plan", "search_agent", "analyse_batch", "write_brief"} <= failed


def test_answers_survive_an_llm_failure(
    fake, script, api, austin, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def down(*args, **kwargs):
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(llm_calls, "apply_answers", down)
    api.get(url__regex=US_SEARCH).respond(200, json=austin)
    script(calls("software engineer"), STOP)
    state, _ = run("Engineer, Texas", tmp_path, ["software", "Austin"])

    assert state["request"].role == "software engineer"
    assert state["request"].location == "Austin, Texas"
    assert state["request"].country_code == "us"
    brief = valid_brief(state)
    assert any("applied them by rule" in e for e in brief.run_notes.errors)


# --- Duplicates and irrelevant results ----------------------------------------------------


def test_duplicates_across_queries_are_counted_once(fake, script, api, bangalore, tmp_path) -> None:
    api.get(url__regex=IN_SEARCH).respond(200, json=bangalore)
    script(calls("data analyst", "data analytics"), STOP)
    state, _ = run("Data Analyst, Bangalore", tmp_path)
    brief = valid_brief(state)
    assert brief.run_notes.postings_fetched == 2 * len(bangalore["results"])
    assert len(set(state["stats"].posting_ids)) == brief.run_notes.postings_analysed
    assert brief.run_notes.postings_analysed <= len(bangalore["results"])


def test_irrelevant_results_are_dropped_by_title_and_by_the_batch_model(
    fake, script, api, bangalore, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = [dict(item) for item in bangalore["results"]]
    raw[0] = {**raw[0], "id": "entry-1", "title": "Data Entry Operator"}
    api.get(url__regex=IN_SEARCH).respond(200, json={**bangalore, "results": raw})
    script(calls("data analyst"), STOP)
    judged_out: list[str] = []

    def batch(role: str, items: list[dict]) -> BatchAnalysis:
        judged_out.extend(item["id"] for item in items[:3])
        return BatchAnalysis(
            results=[
                PostingAnalysis(posting_id=item["id"], relevant=n >= 3, skills=[])
                for n, item in enumerate(items)
            ]
        )

    monkeypatch.setattr(llm_calls, "analyse_batch", batch)
    state, _ = run("Data Analyst, Bangalore", tmp_path)
    brief = valid_brief(state)
    kept = set(state["stats"].posting_ids)
    assert "entry-1" not in {p.id for p in state["postings"]}  # The title filter.
    assert not kept & set(judged_out)  # The batch model's judgement.
    assert any("not to be this role" in a for a in brief.run_notes.assumptions)


# --- Remote work --------------------------------------------------------------------------


def test_remote_request_asks_for_a_country_and_searches_remote_roles(
    fake, script, api, austin, tmp_path
) -> None:
    raw = [dict(item) for item in austin["results"]]
    for n, item in enumerate(raw):
        item["title"] = "Rust Developer"
        if n % 2 == 0:
            item["description"] = "Fully remote role. " + item.get("description", "")
    route = api.get(url__regex=US_SEARCH).respond(200, json={**austin, "results": raw})
    script(calls("rust developer"), STOP)
    state, pauses = run("Rust developer, remote", tmp_path, ["United States"])

    assert pauses == 1
    assert state["request"].work_mode == "remote"
    assert state["request"].country_code == "us"
    assert "remote" in route.calls[0].request.url.params["what"]
    brief = valid_brief(state)
    remote = next(i for i in brief.insights if "remote" in i.finding.casefold())
    assert remote.evidence_count == len(state["stats"].remote_posting_ids) > 0


# --- The pure pieces behind the remote and rule-fallback rows -----------------------------


@pytest.mark.parametrize(
    ("role", "location", "expected"),
    [
        ("Rust developer", "remote", ("Rust developer", None)),
        ("Rust developer", "Remote, India", ("Rust developer", "India")),
        ("Rust developer", "work from home", ("Rust developer", None)),
        ("Remote Rust developer", "Pune", ("Rust developer", "Pune")),
        ("Nurse", "Anywhere", ("Nurse", None)),
    ],
)
def test_split_remote(role: str, location: str, expected: tuple) -> None:
    result = split_remote(HiringRequest(role=role, location=location))
    assert (result.role, result.location) == expected
    assert result.work_mode == "remote"


def test_a_normal_location_is_not_remote() -> None:
    request = HiringRequest(role="Nurse", location="London")
    assert split_remote(request) == request


def test_remote_with_no_place_asks_for_a_country() -> None:
    findings = rule_findings(HiringRequest(role="Rust developer", work_mode="remote"))
    assert [f.field for f in findings] == ["location"]
    assert "country" in findings[0].question and findings[0].default == "United States"


def test_remote_postings_are_found_in_title_or_snippet() -> None:
    base = copies(5)
    texts = ["Remote - Data Analyst", "Work from home", "Hybrid, 3 days in office", "", "WFH ok"]
    postings = [
        p.model_copy(update={"title": "Data Analyst", "description": t})
        for p, t in zip(base, texts, strict=True)
    ]
    assert remote_postings(postings) == ["edge-0", "edge-1", "edge-4"]


def _question(text: str, default: str, field: str) -> ClarifyQuestion:
    return ClarifyQuestion(question=text, default=default, field=field)


@pytest.mark.parametrize(
    ("request_", "question", "answer", "role", "location"),
    [
        (
            ("Engineer", "Texas"),
            ("Which kind?", "Software Engineer", "role"),
            "civil",
            "civil engineer",
            "Texas",
        ),
        (
            ("Engineer", "Texas"),
            ("Which kind?", "Software Engineer", "role"),
            "Software engineer",
            "Software engineer",
            "Texas",
        ),
        (
            ("Engineer", "Texas"),
            ("All of Texas?", "All of Texas", "location"),
            "Austin",
            "Engineer",
            "Austin, Texas",
        ),
        (
            ("Engineer", "Texas"),
            ("All of Texas?", "All of Texas", "location"),
            "not sure",
            "Engineer",
            "Texas",
        ),
        (
            ("Nurse", "Lagos"),
            ("Which country?", "Keep 'Lagos'", "country"),
            "Nigeria",
            "Nurse",
            "Lagos, Nigeria",
        ),
        (
            ("Rust developer", None),
            ("Which country?", "United States", "location"),
            "India",
            "Rust developer",
            "India",
        ),
    ],
)
def test_apply_by_rule(request_, question, answer, role, location) -> None:
    request = HiringRequest(role=request_[0], location=request_[1])
    result = apply_by_rule(request, [_question(*question)], [answer])
    assert (result.role, result.location) == (role, location)
