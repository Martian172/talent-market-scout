"""Confidence tags, the hiring outlook, the brief writer and its number check, rendering."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest
from fakes import PATCHED, FakeLLM

from scout import llm_calls
from scout.analysis.confidence import pay_confidence, skill_confidence, tag
from scout.analysis.outlook import outlook
from scout.graph import build_graph
from scout.nodes.write_brief import (
    candidates,
    facts_text,
    numbers_in,
    write_brief,
    wrong_numbers,
)
from scout.render import to_markdown
from scout.schemas import (
    QA,
    BriefDraft,
    DraftFinding,
    EmployerCount,
    HiringRequest,
    MarketBrief,
    MarketStats,
    SalaryStats,
    SearchPlan,
    SkillCount,
)
from scout.tools.adzuna import normalise

FIXTURES = Path(__file__).parent / "fixtures"
REQUEST = HiringRequest(
    role="Data Analyst", location="Bangalore", country_code="in", currency="INR"
)


def salary(n: int, p25: float, median: float, p75: float) -> SalaryStats:
    return SalaryStats(
        currency="INR",
        period="annual",
        median=median,
        p25=p25,
        p75=p75,
        disclosed_count=n,
        disclosure_share=0.1,
        posting_ids=[f"s{i}" for i in range(n)],
    )


def market(
    n: int = 61,
    *,
    employers: int = 54,
    recent_14: float = 0.67,
    stale: float = 0.2,
    pay: SalaryStats | None = None,
    skills: list[SkillCount] | None = None,
) -> MarketStats:
    return MarketStats(
        relevant_postings=n,
        posting_ids=[f"p{i}" for i in range(n)],
        share_last_7_days=min(recent_14, 0.34),
        share_last_14_days=recent_14,
        share_last_30_days=0.98,
        share_older_than_30_days=0.02,
        share_stale=stale,
        distinct_employers=employers,
        top_employers=[EmployerCount(name="IBM", count=3, posting_ids=["p0", "p1", "p2"])]
        if n
        else [],
        salary=pay,
        skills=skills if skills is not None else [],
    )


SKILLS = [
    SkillCount(skill="SQL", count=6, share=6 / 61, posting_ids=[f"p{i}" for i in range(6)]),
    SkillCount(skill="Python", count=3, share=3 / 61, posting_ids=["p0", "p1", "p2"]),
    SkillCount(skill="Power BI", count=2, share=2 / 61, posting_ids=["p3", "p4"]),
    SkillCount(skill="Spark", count=2, share=2 / 61, posting_ids=["p5", "p6"]),
]
PAY = salary(6, 1_100_000, 1_275_000, 1_562_500)


def brief_state(stats: MarketStats, **extra) -> dict:
    return {
        "request": REQUEST,
        "stats": stats,
        "coverage_ok": True,
        "fetch_attempt": 0,
        "fetched_count": 150,
        "qa_log": [QA(question="Which city?", answer="Bangalore")],
        "assumptions": ["Currency not given; reporting pay in INR."],
        "errors": [],
        **extra,
    }


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeLLM:
    llm = FakeLLM()
    for name in PATCHED:
        monkeypatch.setattr(llm_calls, name, getattr(llm, name))
    return llm


# --- Confidence ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("evidence", "consistent", "expected"),
    [
        (9, True, "Low"),
        (10, True, "Medium"),
        (29, True, "Medium"),
        (30, True, "High"),
        (30, False, "Medium"),  # Plenty of postings, mixed signal.
        (500, False, "Medium"),
        (9, False, "Low"),
    ],
)
def test_confidence_boundaries(evidence: int, consistent: bool, expected: str) -> None:
    assert tag(evidence, consistent) == expected


def test_a_thin_search_caps_confidence_at_low() -> None:
    assert tag(500, True, thin_search=True) == "Low"


@pytest.mark.parametrize(
    ("n", "p25", "p75", "expected"),
    [
        (20, 80, 120, "High"),  # Spread (120 - 80) / 100 = 0.4, under 0.5.
        (19, 80, 120, "Medium"),  # One salary short of 20.
        (20, 75, 125, "Medium"),  # Spread exactly 0.5 is not under 0.5: mixed.
        (9, 80, 120, "Low"),
    ],
)
def test_pay_confidence(n: int, p25: float, p75: float, expected: str) -> None:
    assert pay_confidence(salary(n, p25, 100, p75)) == expected


@pytest.mark.parametrize(
    ("count", "share", "expected"),
    [(30, 0.40, "High"), (30, 0.39, "Medium"), (12, 0.80, "Medium"), (6, 0.10, "Low")],
)
def test_skill_confidence(count: int, share: float, expected: str) -> None:
    assert skill_confidence(SkillCount(skill="SQL", count=count, share=share)) == expected


# --- Hiring outlook -----------------------------------------------------------------------


def test_stale_postings_make_a_role_hard_to_fill() -> None:
    assert outlook(market(stale=0.40), retries_used=0).label == "Hard to fill"
    assert outlook(market(stale=0.39), retries_used=0).label != "Hard to fill"


def test_a_rare_role_after_broadening_is_hard_to_fill() -> None:
    rare = market(14, employers=10)
    assert outlook(rare, retries_used=1).label == "Hard to fill"
    assert outlook(rare, retries_used=0).label == "Favourable"  # Not broadened: no signal.


def test_no_postings_is_hard_to_fill() -> None:
    assert outlook(market(0, employers=0), retries_used=2).label == "Hard to fill"


def test_many_recent_employers_is_competitive() -> None:
    result = outlook(market(employers=15, recent_14=0.50), retries_used=0)
    assert result.label == "Competitive"
    assert any("15 employers" in s for s in result.signals)


@pytest.mark.parametrize(("employers", "recent"), [(14, 0.9), (54, 0.49)])
def test_otherwise_favourable(employers: int, recent: float) -> None:
    assert outlook(market(employers=employers, recent_14=recent), retries_used=0).label == (
        "Favourable"
    )


def test_hard_to_fill_wins_over_competitive() -> None:
    assert outlook(market(employers=54, recent_14=0.9, stale=0.5), retries_used=0).label == (
        "Hard to fill"
    )


# --- The number check ---------------------------------------------------------------------


def test_numbers_are_read_with_commas_and_percent_signs() -> None:
    assert numbers_in("INR 1,275,000; 34% of 61 postings") == {1_275_000, 34, 61}


def test_the_check_catches_a_number_not_in_the_facts() -> None:
    allowed = numbers_in("median annual pay INR 1,275,000; 61 relevant postings")
    good = BriefDraft(
        summary="There are 61 postings. Median pay is INR 1,275,000.",
        job_title="Data Analyst",
        outlook_reason="Many employers.",
    )
    rounded = good.model_copy(
        update={"summary": "There are 61 postings. Pay is about 1.3 million."}
    )
    assert wrong_numbers(good, allowed) == []
    assert wrong_numbers(rounded, allowed) == ["1.3"]


# --- write_brief --------------------------------------------------------------------------


def draft(summary: str = "Demand is strong. Pay data is thin.", **changes) -> BriefDraft:
    return BriefDraft(
        summary=summary,
        findings=changes.pop("findings", []),
        job_title=changes.pop("job_title", "Data Analyst"),
        lead_skills=changes.pop("lead_skills", ["SQL", "Python"]),
        outlook_reason=changes.pop("outlook_reason", "Many employers are hiring now."),
    )


def test_a_wrong_number_gets_one_retry_with_the_error(monkeypatch) -> None:
    feedback: list[str | None] = []
    replies = [
        draft("There are 70 postings. Pay is steady."),
        draft("There are 61 postings. Pay is steady."),
    ]

    def writer(facts: str, fb: str | None = None) -> BriefDraft:
        feedback.append(fb)
        return replies[len(feedback) - 1]

    monkeypatch.setattr(llm_calls, "write_brief", writer)
    update = write_brief(brief_state(market(pay=PAY, skills=SKILLS)))
    assert feedback[0] is None and "70" in feedback[1]
    assert update["brief"].summary == "There are 61 postings. Pay is steady."
    assert update["errors"] == []


def test_two_wrong_drafts_fall_back_to_a_rule_only_brief(monkeypatch) -> None:
    calls: list[int] = []

    def writer(facts: str, fb: str | None = None) -> BriefDraft:
        calls.append(1)
        return draft("Median pay is INR 1,300,000. Demand is strong.")

    monkeypatch.setattr(llm_calls, "write_brief", writer)
    stats = market(pay=PAY, skills=SKILLS)
    update = write_brief(brief_state(stats))
    brief = update["brief"]
    assert len(calls) == 2
    assert any("twice" in e for e in update["errors"])
    assert "1,275,000" in brief.summary and "1,300,000" not in brief.summary
    # Every number in the rule-only brief comes from the facts the code computed.
    state = brief_state(stats)
    facts = facts_text(
        state, stats, candidates(stats, thin_search=False), outlook(stats, retries_used=0)
    )
    texts = [brief.summary, brief.hiring_outlook.reason, *(i.finding for i in brief.insights)]
    assert set().union(*(numbers_in(t) for t in texts)) <= numbers_in(facts)


def test_a_failing_model_falls_back_to_rules(monkeypatch) -> None:
    def broken(facts: str, fb: str | None = None) -> BriefDraft:
        raise RuntimeError("model down")

    monkeypatch.setattr(llm_calls, "write_brief", broken)
    update = write_brief(brief_state(market(pay=PAY, skills=SKILLS)))
    assert update["brief"].hiring_outlook.label == "Competitive"
    assert any(e.startswith("write_brief: the LLM failed") for e in update["errors"])


def test_labels_confidence_and_ids_come_from_code_not_the_model(monkeypatch) -> None:
    findings = [DraftFinding(key="pay", finding="Median annual pay is INR 1,275,000.")]
    monkeypatch.setattr(llm_calls, "write_brief", lambda facts, fb=None: draft(findings=findings))
    stats = market(pay=PAY, skills=SKILLS)
    brief = write_brief(brief_state(stats))["brief"]
    expected = candidates(stats, thin_search=False)
    assert [i.confidence for i in brief.insights] == [c.confidence for c in expected]
    assert [i.posting_ids for i in brief.insights] == [c.posting_ids for c in expected]
    pay_insight = next(i for i in brief.insights if i.dimension == "compensation")
    assert pay_insight.finding == "Median annual pay is INR 1,275,000."
    assert pay_insight.evidence_count == 6 and pay_insight.confidence == "Low"
    band = brief.recommendations.salary_band
    assert (band.currency, band.period, band.low, band.high) == (
        "INR",
        "annual",
        1_100_000,
        1_562_500,
    )
    assert brief.hiring_outlook.label == "Competitive"


def test_lead_skills_are_checked_and_topped_up(monkeypatch) -> None:
    monkeypatch.setattr(
        llm_calls, "write_brief", lambda facts, fb=None: draft(lead_skills=["Rust", "Python"])
    )
    brief = write_brief(brief_state(market(pay=PAY, skills=SKILLS)))["brief"]
    assert brief.recommendations.lead_skills == ["Python", "SQL", "Power BI"]


def test_a_thin_search_marks_every_insight_low(fake: FakeLLM) -> None:
    stats = market(pay=salary(25, 90, 100, 110), skills=SKILLS)
    brief = write_brief(brief_state(stats, coverage_ok=False, fetch_attempt=2))["brief"]
    assert {i.confidence for i in brief.insights} == {"Low"}
    assert brief.run_notes.retries_used == 2


def test_zero_postings_skip_the_llm_and_advise_widening(fake: FakeLLM) -> None:
    brief = write_brief(brief_state(market(0, employers=0), coverage_ok=False))["brief"]
    assert fake.calls["write_brief"] == 0
    assert brief.insights == []
    assert brief.hiring_outlook.label == "Hard to fill"
    assert "wider location" in brief.summary
    assert brief.recommendations.salary_band is None
    assert brief.recommendations.lead_skills == []


def test_rule_only_brief_survives_names_with_full_stops(monkeypatch) -> None:
    monkeypatch.setattr(llm_calls, "write_brief", lambda facts, fb=None: 1 / 0)
    odd = REQUEST.model_copy(update={"role": "Sr. Data Analyst", "location": "St. Louis"})
    brief = write_brief(brief_state(market(pay=PAY), request=odd))["brief"]
    assert brief.role == "Sr. Data Analyst"
    assert MarketBrief.model_validate(brief.model_dump())  # Still 2-3 sentences.


def test_run_notes_carry_the_run(fake: FakeLLM) -> None:
    notes = write_brief(brief_state(market(pay=PAY, skills=SKILLS)))["brief"].run_notes
    assert notes.postings_fetched == 150 and notes.postings_analysed == 61
    assert notes.questions_and_answers[0].answer == "Bangalore"
    assert notes.assumptions == ["Currency not given; reporting pay in INR."]


# --- Markdown and JSON --------------------------------------------------------------------


def test_markdown_and_json_say_the_same_thing(fake: FakeLLM) -> None:
    brief = write_brief(brief_state(market(pay=PAY, skills=SKILLS)))["brief"]
    reloaded = MarketBrief.model_validate_json(brief.model_dump_json())
    assert reloaded == brief
    markdown = to_markdown(reloaded)
    assert to_markdown(brief) == markdown
    for heading in ("## Summary", "## Insights", "## Recommendations", "## Hiring outlook"):
        assert heading in markdown
    assert "## Run notes" in markdown
    for insight in brief.insights:
        assert f"| {insight.finding} | {insight.confidence} | {insight.evidence_count} |" in (
            markdown
        )
    assert "INR 1,100,000 to 1,562,500 (annual" in markdown
    assert f"**{brief.hiring_outlook.label}**" in markdown
    assert "Postings fetched: 150" in markdown and "Postings analysed: 61" in markdown


# --- The whole graph ----------------------------------------------------------------------


def test_the_graph_ends_with_a_valid_brief(fake: FakeLLM) -> None:
    raw = json.loads((FIXTURES / "adzuna_in_data_analyst_bangalore.json").read_text("utf-8"))
    postings = [normalise(item) for item in raw["results"]]
    plan = SearchPlan(
        title_variants=["data analyst"],
        where="Bangalore",
        country_code="in",
        max_days_old=30,
        target_postings=80,
        min_relevant=30,
    )
    graph = build_graph()
    config = {"configurable": {"thread_id": uuid.uuid4().hex}}
    graph.update_state(
        config,
        {"postings": postings, "request": REQUEST, "search_plan": plan, "coverage_ok": True},
        as_node="coverage",
    )
    graph.invoke(None, config)
    snapshot = graph.get_state(config)
    brief = snapshot.values["brief"]
    assert snapshot.next == ()
    assert fake.calls["write_brief"] == 1
    assert brief.run_notes.postings_analysed == snapshot.values["stats"].relevant_postings
    assert brief.recommendations.salary_band.currency == "INR"
    assert "## Hiring outlook" in to_markdown(brief)
