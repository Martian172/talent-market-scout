"""Salary maths: pay period, annualising, currency, exclusions, outliers, percentiles.

Expected numbers are worked out by hand in the comments, so a reviewer can check them
without running anything.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from scout.analysis.salary import (
    annualise,
    convert,
    detect_period,
    posting_salary,
    remove_outliers,
    salary_stats,
)
from scout.schemas import Posting
from scout.tools.adzuna import normalise

FIXTURES = Path(__file__).parent / "fixtures"
# A made-up rate table so the tests never depend on today's real rates: USD per unit.
RATES = {"USD": 1.0, "INR": 0.0125, "GBP": 1.25}


def make(
    pid: str,
    low: float | None,
    high: float | None = None,
    *,
    predicted: bool = False,
    text: str = "",
) -> Posting:
    return Posting(
        id=pid,
        title="Data Analyst",
        created=datetime(2026, 12, 1, tzinfo=UTC),
        description=text,
        salary_min=low,
        salary_max=low if high is None else high,
        salary_is_predicted=predicted,
    )


# --- Pay period ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "value", "currency", "period"),
    [
        ("Pay: $45 per hour", 45, "USD", "hour"),
        ("$45/hr, weekend shifts", 45, "USD", "hour"),
        ("Hourly rate 40-50", 45, "USD", "hour"),
        ("Day rate: 400 per day", 400, "GBP", "day"),
        ("Paid 1,200 per week", 1200, "USD", "week"),
        ("Stipend 65,000 per month", 65_000, "INR", "month"),
        ("Rs 65,000/month in hand", 65_000, "INR", "month"),
        ("CTC 12 LPA", 1_200_000, "INR", "year"),
        ("GBP 45,000 per annum", 45_000, "GBP", "year"),
    ],
)
def test_period_from_text(text: str, value: float, currency: str, period: str) -> None:
    assert detect_period(text, value, currency) == period


@pytest.mark.parametrize(
    ("value", "currency", "period"),
    [
        (45, "USD", "hour"),  # Too small for a day, month or year.
        (350, "USD", "day"),
        (6_000, "USD", "month"),
        (120_000, "USD", "year"),
        (65_000, "INR", "month"),  # A normal Indian monthly salary.
        (1_200_000, "INR", "year"),  # 12 lakh: a normal Indian annual salary.
    ],
)
def test_period_from_magnitude_when_the_text_says_nothing(
    value: float, currency: str, period: str
) -> None:
    assert detect_period("Great team, hybrid working.", value, currency) == period


def test_magnitude_overrules_a_text_cue_that_cannot_be_true() -> None:
    # 1,200,000 INR an hour is impossible; the posting mentions "per hour" for something else.
    assert detect_period("Overtime paid per hour.", 1_200_000, "INR") == "year"


def test_words_that_only_look_like_cues_are_ignored() -> None:
    # "daily stand-ups" and "monthly reports" describe the work, not the pay.
    assert detect_period("Daily stand-ups and monthly reports.", 120_000, "USD") == "year"


def test_a_value_that_fits_no_period_is_unusable() -> None:
    assert detect_period("", 1, "USD") is None  # $1 is not a wage for any period.


def test_unknown_currency_is_taken_as_annual() -> None:
    assert detect_period("", 50_000, "XYZ") == "year"


@pytest.mark.parametrize(
    ("value", "period", "annual"),
    [
        (50, "hour", 104_000),  # 50 x 2080
        (400, "day", 104_000),  # 400 x 260
        (2_000, "week", 104_000),  # 2000 x 52
        (8_000, "month", 96_000),  # 8000 x 12
        (90_000, "year", 90_000),
    ],
)
def test_annualise(value: float, period: str, annual: float) -> None:
    assert annualise(value, period) == annual


# --- One salary per posting ---------------------------------------------------------------


def test_posting_salary_is_the_midpoint_or_the_one_bound_given() -> None:
    assert posting_salary(make("a", 100_000, 140_000)) == 120_000
    only_min = make("b", 90_000).model_copy(update={"salary_max": None})
    only_max = make("c", None, 80_000).model_copy(update={"salary_min": None})
    assert posting_salary(only_min) == 90_000
    assert posting_salary(only_max) == 80_000
    assert posting_salary(make("d", None, None)) is None


# --- Currency -----------------------------------------------------------------------------


def test_convert_uses_the_rate_table_and_reports_the_rate() -> None:
    amount, rate = convert(1_600_000, "INR", "USD", RATES)
    assert rate == pytest.approx(0.0125)
    assert amount == pytest.approx(20_000)  # 1,600,000 x 0.0125


def test_convert_between_two_non_usd_currencies_goes_through_usd() -> None:
    amount, rate = convert(100_000, "INR", "GBP", RATES)
    assert rate == pytest.approx(0.0125 / 1.25)  # 0.01 GBP per INR
    assert amount == pytest.approx(1_000)


def test_same_currency_is_not_converted() -> None:
    assert convert(500, "INR", "INR", RATES) == (500, 1.0)


# --- Outliers -----------------------------------------------------------------------------


def test_outliers_outside_one_and_a_half_iqr_are_removed_and_counted() -> None:
    values = [("a", 10.0), ("b", 11.0), ("c", 12.0), ("d", 13.0), ("e", 100.0)]
    # Inclusive quartiles of 10,11,12,13,100: q1 = 11, q3 = 13, IQR = 2.
    # Fences: 11 - 3 = 8 and 13 + 3 = 16, so only 100 is dropped.
    kept, removed = remove_outliers(values)
    assert [pid for pid, _ in kept] == ["a", "b", "c", "d"]
    assert removed == 1


def test_outliers_are_not_judged_on_fewer_than_four_values() -> None:
    values = [("a", 10.0), ("b", 11.0), ("c", 500.0)]
    assert remove_outliers(values) == (values, 0)


# --- The whole calculation ----------------------------------------------------------------


def test_salary_stats_on_the_recorded_bangalore_postings() -> None:
    """Hand check on real data: 6 of 50 postings give a salary, all annual INR.

    Midpoints: 1.6M (1.2M-2.0M), 1.45M (1.1M-1.8M), 1.1M (0.7M-1.5M) twice, 0.6M, 1.95M.
    Sorted: 0.6, 1.1, 1.1, 1.45, 1.6, 1.95 (millions).
    Median = (1.1 + 1.45) / 2 = 1.275M.
    Inclusive quartiles: p25 at position 1.25 -> 1.1M; p75 at 3.75 -> 1.45 + 0.75 x 0.15
    = 1.5625M. Fences 0.40625M and 2.25625M, so no outliers.
    """
    raw = json.loads((FIXTURES / "adzuna_in_data_analyst_bangalore.json").read_text("utf-8"))
    postings = [normalise(item) for item in raw["results"]]
    result = salary_stats(postings, "INR", "INR", rates=RATES)
    stats = result.stats
    assert stats is not None
    assert stats.currency == "INR" and stats.period == "annual"
    assert stats.median == pytest.approx(1_275_000)
    assert stats.p25 == pytest.approx(1_100_000)
    assert stats.p75 == pytest.approx(1_562_500)
    assert stats.disclosed_count == 6
    assert stats.disclosure_share == pytest.approx(6 / 50)
    assert stats.outliers_removed == 0
    assert len(stats.posting_ids) == 6


def test_salary_stats_converts_and_logs_the_rate() -> None:
    postings = [make("a", 1_000_000), make("b", 1_200_000), make("c", 1_400_000)]
    result = salary_stats(postings, "INR", "USD", rates=RATES, rates_as_of="2026-12-01")
    stats = result.stats
    assert stats.currency == "USD" and stats.source_currency == "INR"
    assert stats.fx_rate == pytest.approx(0.0125)
    assert stats.median == pytest.approx(15_000)  # 1,200,000 x 0.0125
    assert any("0.0125" in note and "2026-12-01" in note for note in result.notes)


def test_predicted_salaries_are_excluded_from_figures_and_disclosure() -> None:
    postings = [
        make("real1", 100_000),
        make("real2", 120_000),
        make("guess1", 300_000, predicted=True),
        make("guess2", 310_000, predicted=True),
    ]
    stats = salary_stats(postings, "USD", "USD", rates=RATES).stats
    assert stats.posting_ids == ["real1", "real2"]
    assert stats.median == pytest.approx(110_000)
    assert stats.disclosure_share == pytest.approx(2 / 4)
    assert stats.excluded_predicted == 2


def test_hourly_and_monthly_pay_end_up_annual() -> None:
    postings = [
        make("h", 50, text="$50 per hour"),  # 104,000
        make("m", 8_000, text="$8,000 per month"),  # 96,000
        make("y", 100_000),  # 100,000
    ]
    stats = salary_stats(postings, "USD", "USD", rates=RATES).stats
    assert stats.period == "annual"
    assert stats.median == pytest.approx(100_000)
    assert stats.p25 == pytest.approx(98_000)  # Halfway between 96,000 and 100,000.
    assert stats.p75 == pytest.approx(102_000)  # Halfway between 100,000 and 104,000.


def test_unusable_and_outlier_salaries_are_counted_not_used() -> None:
    # 100k..105k plus 400k. Inclusive quartiles of the seven: q1 = 101.5k, q3 = 104.5k,
    # IQR = 3k, upper fence 109k, so 400k is an outlier. $1 fits no pay period: unusable.
    postings = [make(str(i), 100_000 + i * 1_000) for i in range(6)]
    postings += [make("huge", 400_000), make("tiny", 1)]
    stats = salary_stats(postings, "USD", "USD", rates=RATES).stats
    assert "huge" not in stats.posting_ids and "tiny" not in stats.posting_ids
    assert stats.outliers_removed == 1
    assert stats.excluded_unusable == 1
    assert stats.disclosed_count == 8  # Both still disclosed pay; it just was not usable.


def test_a_single_salary_gives_equal_percentiles() -> None:
    stats = salary_stats([make("a", 70_000)], "USD", "USD", rates=RATES).stats
    assert stats.p25 == stats.median == stats.p75 == 70_000


def test_no_usable_salaries_gives_none_without_error() -> None:
    assert salary_stats([], "USD", "USD", rates=RATES).stats is None
    guesses = [make("g", 100_000, predicted=True)]
    result = salary_stats(guesses, "USD", "USD", rates=RATES)
    assert result.stats is None
    assert any("predicted" in note for note in result.notes)


def test_unknown_target_currency_keeps_the_source_currency_and_says_so() -> None:
    result = salary_stats([make("a", 1_000_000)], "INR", "XYZ", rates=RATES)
    assert result.stats.currency == "INR"
    assert any("XYZ" in note for note in result.notes)
