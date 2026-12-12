"""Salary normalisation to one currency and period, and pay percentiles.

Everything here is plain Python on posting fields; the LLM never touches a pay figure.
"""

from __future__ import annotations

import re
import statistics
from collections.abc import Iterable, Mapping
from typing import Literal, NamedTuple

from scout.config import (
    DAYS_PER_YEAR,
    FX_RATES_AS_OF,
    FX_RATES_TO_USD,
    HOURS_PER_YEAR,
    MONTHS_PER_YEAR,
    OUTLIER_IQR_FACTOR,
    OUTLIER_MIN_VALUES,
    PAY_ANNUAL_RANGE,
    WEEKS_PER_YEAR,
)
from scout.schemas import Posting, SalaryStats

Period = Literal["hour", "day", "week", "month", "year"]

PER_YEAR: dict[Period, float] = {
    "hour": HOURS_PER_YEAR,
    "day": DAYS_PER_YEAR,
    "week": WEEKS_PER_YEAR,
    "month": MONTHS_PER_YEAR,
    "year": 1,
}

# Phrases that state a pay period. Bare "daily", "weekly" and "monthly" are left out on
# purpose: in job ads they usually describe the work ("daily stand-ups"), not the pay.
_CUES: dict[Period, re.Pattern[str]] = {
    "hour": re.compile(r"per\s+hour|an\s+hour|/\s*(?:hr|hour)\b|\bhourly\b|\bp/?h\b", re.I),
    "day": re.compile(r"per\s+day|a\s+day\b|/\s*day\b|\bday\s+rate\b", re.I),
    "week": re.compile(r"per\s+week|a\s+week\b|/\s*(?:wk|week)\b", re.I),
    "month": re.compile(
        r"per\s+month|a\s+month\b|/\s*(?:mo|month)\b|monthly\s+(?:salary|pay|ctc|stipend)",
        re.I,
    ),
    "year": re.compile(
        r"per\s+(?:annum|year)|a\s+year\b|/\s*(?:yr|year)\b|\bp\.?a\.?(?=\W|$)|\blpa\b|\bctc\b"
        r"|\bannual(?:ly)?\b",
        re.I,
    ),
}
# Largest period first: when a figure would fit two periods, annual is the safer reading
# because Adzuna and most employers quote annual pay.
_BY_SIZE: tuple[Period, ...] = ("year", "month", "day", "hour")


class SalaryResult(NamedTuple):
    """The figures (None when no salary is usable) and notes for the run's assumptions."""

    stats: SalaryStats | None
    notes: list[str]


def _plausible(value: float, period: Period, currency: str) -> bool:
    low, high = PAY_ANNUAL_RANGE[currency]
    return low / PER_YEAR[period] <= value <= high / PER_YEAR[period]


def detect_period(text: str, value: float, currency: str) -> Period | None:
    """Which period a pay figure is for: a stated period if the figure is plausible for it,
    otherwise the one its size fits. None when the figure fits no period at all."""
    if currency not in PAY_ANNUAL_RANGE:
        return "year"  # No sense of scale for this currency; annual is Adzuna's default.
    for period, cue in _CUES.items():
        if cue.search(text or "") and _plausible(value, period, currency):
            return period
    for period in _BY_SIZE:
        if _plausible(value, period, currency):
            return period
    return None


def annualise(value: float, period: Period) -> float:
    return value * PER_YEAR[period]


def posting_salary(posting: Posting) -> float | None:
    """One figure per posting: the midpoint of the range, or the one bound given."""
    bounds = [v for v in (posting.salary_min, posting.salary_max) if v is not None and v > 0]
    return sum(bounds) / len(bounds) if bounds else None


def convert(
    amount: float, source: str, target: str, rates: Mapping[str, float] = FX_RATES_TO_USD
) -> tuple[float, float]:
    """Convert through US dollars; returns the amount and the rate used (target per source).

    Raises KeyError for a currency the table does not cover.
    """
    if source == target:
        return amount, 1.0
    rate = rates[source] / rates[target]
    return amount * rate, rate


def remove_outliers(
    values: list[tuple[str, float]], factor: float = OUTLIER_IQR_FACTOR
) -> tuple[list[tuple[str, float]], int]:
    """Drop (id, value) pairs outside the Tukey fences; returns the kept pairs and the count."""
    if len(values) < OUTLIER_MIN_VALUES:
        return values, 0
    q1, _, q3 = statistics.quantiles([v for _, v in values], n=4, method="inclusive")
    low, high = q1 - factor * (q3 - q1), q3 + factor * (q3 - q1)
    kept = [(pid, v) for pid, v in values if low <= v <= high]
    return kept, len(values) - len(kept)


def _percentiles(values: list[float]) -> tuple[float, float, float]:
    if len(values) == 1:
        return values[0], values[0], values[0]
    q1, median, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return q1, median, q3


def salary_stats(
    postings: Iterable[Posting],
    source_currency: str,
    target_currency: str | None,
    *,
    rates: Mapping[str, float] = FX_RATES_TO_USD,
    rates_as_of: str = FX_RATES_AS_OF,
) -> SalaryResult:
    """Annual pay in one currency from disclosed, non-predicted salaries."""
    postings = list(postings)
    notes: list[str] = []
    target = target_currency or source_currency
    rate = 1.0
    if target != source_currency:
        try:
            _, rate = convert(1.0, source_currency, target, rates)
        except KeyError:
            notes.append(
                f"No exchange rate for {source_currency} to {target}; "
                f"pay is shown in {source_currency}."
            )
            target = source_currency

    predicted = sum(1 for p in postings if p.salary_is_predicted and posting_salary(p))
    disclosed = [p for p in postings if not p.salary_is_predicted and posting_salary(p)]
    annual: list[tuple[str, float]] = []
    for posting in disclosed:
        value = posting_salary(posting) or 0.0
        period = detect_period(f"{posting.title} {posting.description}", value, source_currency)
        if period is not None:
            annual.append((posting.id, annualise(value, period) * rate))
    unusable = len(disclosed) - len(annual)
    kept, outliers = remove_outliers(annual)

    if predicted:
        notes.append(
            f"Left out {predicted} predicted salaries (Adzuna estimates, not disclosed pay)."
        )
    if unusable:
        notes.append(f"Left out {unusable} disclosed salaries that fit no plausible pay period.")
    if outliers:
        noun = "salary" if outliers == 1 else "salaries"
        notes.append(f"Left out {outliers} outlier {noun} (outside 1.5 x IQR).")
    if not kept:
        return SalaryResult(None, notes)
    if rate != 1.0:
        notes.append(
            f"Converted pay from {source_currency} to {target} at 1 {source_currency} = "
            f"{rate:.4g} {target} (fixed rate as of {rates_as_of})."
        )

    p25, median, p75 = _percentiles(sorted(v for _, v in kept))
    stats = SalaryStats(
        currency=target,
        period="annual",
        median=median,
        p25=p25,
        p75=p75,
        disclosed_count=len(disclosed),
        disclosure_share=len(disclosed) / len(postings),
        outliers_removed=outliers,
        excluded_predicted=predicted,
        excluded_unusable=unusable,
        source_currency=source_currency,
        fx_rate=rate,
        fx_rates_as_of=rates_as_of,
        posting_ids=[pid for pid, _ in kept],
    )
    return SalaryResult(stats, notes)
