"""Schema validators and JSON round-trip of the market brief."""

from __future__ import annotations

import inspect
from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from scout import schemas
from scout.schemas import (
    QA,
    ClarifyQuestion,
    ClarityAssessment,
    HiringOutlook,
    HiringRequest,
    Insight,
    MarketBrief,
    Recommendations,
    RunNotes,
    SalaryBand,
    SalaryStats,
    count_sentences,
)

TWO_SENTENCES = "Demand is strong in Bangalore. Pay is in line with the market."


def make_brief(**overrides: Any) -> MarketBrief:
    """A valid brief; tests override one field to check a single rule."""
    data: dict[str, Any] = {
        "role": "Data Analyst",
        "location": "Bangalore",
        "generated_at": datetime(2026, 12, 12, 10, 30, tzinfo=UTC),
        "summary": TWO_SENTENCES,
        "insights": [
            Insight(
                dimension="skills",
                finding="SQL appears in 72% of 50 postings.",
                confidence="High",
                evidence_count=36,
                posting_ids=["a1", "a2"],
            )
        ],
        "recommendations": Recommendations(
            job_title="Data Analyst",
            salary_band=SalaryBand(currency="INR", period="annual", low=600000, high=1200000),
            lead_skills=["SQL", "Excel", "Power BI"],
        ),
        "hiring_outlook": HiringOutlook(
            label="Competitive", reason="42 employers posted in the last 14 days."
        ),
        "run_notes": RunNotes(
            questions_and_answers=[QA(question="Which city?", answer="Bangalore")],
            postings_fetched=60,
            postings_analysed=50,
            retries_used=0,
            assumptions=["Reported pay in INR per year."],
        ),
    }
    data.update(overrides)
    return MarketBrief(**data)


# --- MarketBrief summary ------------------------------------------------------------------


@pytest.mark.parametrize(
    "summary",
    [
        "Only one sentence here.",
        "One. Two. Three. Four.",
        "",
    ],
)
def test_summary_rejects_wrong_sentence_count(summary: str) -> None:
    with pytest.raises(ValidationError, match="2-3 sentences"):
        make_brief(summary=summary)


@pytest.mark.parametrize(
    "summary", [TWO_SENTENCES, TWO_SENTENCES + " Skills centre on SQL and Excel."]
)
def test_summary_accepts_two_or_three_sentences(summary: str) -> None:
    assert make_brief(summary=summary).summary == summary


def test_count_sentences_ignores_decimal_points() -> None:
    assert count_sentences("Median pay is 4.5 lakh. Most roles are permanent.") == 2


# --- ClarityAssessment questions ----------------------------------------------------------


def _questions(n: int) -> list[ClarifyQuestion]:
    return [ClarifyQuestion(question=f"Question {i}?", default=f"Default {i}") for i in range(n)]


@pytest.mark.parametrize("n", [0, 4])
def test_unclear_request_needs_one_to_three_questions(n: int) -> None:
    with pytest.raises(ValidationError, match="1-3 questions"):
        ClarityAssessment(is_clear=False, questions=_questions(n))


@pytest.mark.parametrize("n", [1, 3])
def test_unclear_request_accepts_one_to_three_questions(n: int) -> None:
    assert len(ClarityAssessment(is_clear=False, questions=_questions(n)).questions) == n


def test_clear_request_must_not_ask_questions() -> None:
    with pytest.raises(ValidationError, match="no questions"):
        ClarityAssessment(is_clear=True, questions=_questions(1))


def test_clarify_question_needs_a_default() -> None:
    with pytest.raises(ValidationError):
        ClarifyQuestion(question="Which city?", default="")


# --- RunNotes, Insight ----------------------------------------------------------------------


@pytest.mark.parametrize("retries", [-1, 3])
def test_retries_used_must_be_zero_to_two(retries: int) -> None:
    with pytest.raises(ValidationError):
        RunNotes(postings_fetched=0, postings_analysed=0, retries_used=retries)


def test_evidence_count_cannot_be_negative() -> None:
    with pytest.raises(ValidationError):
        Insight(dimension="demand", finding="x.", confidence="Low", evidence_count=-1)


def test_confidence_must_be_high_medium_or_low() -> None:
    with pytest.raises(ValidationError):
        Insight(dimension="demand", finding="x.", confidence="Very high", evidence_count=1)


def test_outlook_label_must_be_one_of_three() -> None:
    with pytest.raises(ValidationError):
        HiringOutlook(label="Easy", reason="Lots of candidates.")


def test_outlook_reason_must_be_one_line() -> None:
    with pytest.raises(ValidationError, match="one line"):
        HiringOutlook(label="Favourable", reason="First line.\nSecond line.")


# --- Salary band and stats -----------------------------------------------------------------


def test_salary_band_low_cannot_exceed_high() -> None:
    with pytest.raises(ValidationError, match="low must not be above high"):
        SalaryBand(currency="INR", period="annual", low=10, high=5)


@pytest.mark.parametrize(
    "missing", [{"period": "annual"}, {"currency": "INR"}], ids=["no-currency", "no-period"]
)
def test_salary_band_requires_currency_and_period(missing: dict[str, str]) -> None:
    with pytest.raises(ValidationError):
        SalaryBand(low=1, high=2, **missing)


@pytest.mark.parametrize("currency", ["inr", "RUPEES", "IN", ""])
def test_currency_must_be_three_letter_code(currency: str) -> None:
    with pytest.raises(ValidationError):
        SalaryBand(currency=currency, period="annual", low=1, high=2)


def test_salary_stats_percentiles_must_be_in_order() -> None:
    with pytest.raises(ValidationError, match="p25 <= median <= p75"):
        SalaryStats(
            currency="USD",
            period="annual",
            median=50,
            p25=60,
            p75=70,
            disclosed_count=3,
            disclosure_share=0.5,
        )


def test_hiring_request_rejects_bad_country_code() -> None:
    with pytest.raises(ValidationError):
        HiringRequest(role="Engineer", country_code="USA")


def test_hiring_request_leaves_unknown_fields_empty() -> None:
    request = HiringRequest(role="Engineer", location="Texas")
    assert request.seniority is None and request.currency is None
    assert request.period == "annual"


# --- Round trip and descriptions ----------------------------------------------------------


def test_market_brief_round_trips_through_json() -> None:
    brief = make_brief()
    restored = MarketBrief.model_validate_json(brief.model_dump_json())
    assert restored == brief


def test_brief_without_salary_or_insights_is_valid() -> None:
    """The zero-postings brief must still validate."""
    brief = make_brief(
        insights=[],
        recommendations=Recommendations(job_title="Data Analyst"),
    )
    assert brief.recommendations.salary_band is None


def _schema_models() -> list[type[BaseModel]]:
    return [
        obj
        for _, obj in inspect.getmembers(schemas, inspect.isclass)
        if issubclass(obj, BaseModel) and obj.__module__ == schemas.__name__
    ]


@pytest.mark.parametrize("model", _schema_models(), ids=lambda m: m.__name__)
def test_every_field_has_a_description(model: type[BaseModel]) -> None:
    """The LLM reads field descriptions in the JSON schema, so none may be missing."""
    missing = [name for name, field in model.model_fields.items() if not field.description]
    assert not missing, f"{model.__name__} fields without description: {missing}"
