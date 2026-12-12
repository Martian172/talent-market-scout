"""Demand and volume: how recent the postings are and who is hiring."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from scout.analysis.demand import employer_counts, recency_shares
from scout.schemas import Posting

NOW = datetime(2026, 12, 13, 12, 0, tzinfo=UTC)


def make(pid: str, days_old: float, company: str | None = "Acme") -> Posting:
    return Posting(
        id=pid, title="Data Analyst", company=company, created=NOW - timedelta(days=days_old)
    )


def test_recency_shares() -> None:
    ages = [1, 6, 7, 10, 14, 20, 30, 31, 45, 60]  # Ten postings, by age in days.
    postings = [make(str(i), age) for i, age in enumerate(ages)]
    recency = recency_shares(postings, NOW)
    assert recency.last_7_days == pytest.approx(3 / 10)  # 1, 6, 7
    assert recency.last_14_days == pytest.approx(5 / 10)  # plus 10, 14
    assert recency.last_30_days == pytest.approx(7 / 10)  # plus 20, 30
    assert recency.older_than_30_days == pytest.approx(3 / 10)  # 31, 45, 60


def test_recency_of_no_postings_is_all_zero() -> None:
    recency = recency_shares([], NOW)
    assert (recency.last_7_days, recency.last_30_days, recency.older_than_30_days) == (0, 0, 0)


def test_future_dates_count_as_new() -> None:
    """Clock differences can put a posting a few minutes in the future; it is still new."""
    assert recency_shares([make("a", -0.01)], NOW).last_7_days == 1


def test_employers_ignore_case_and_spacing_and_skip_missing_names() -> None:
    postings = [
        make("1", 1, "IBM"),
        make("2", 1, "ibm "),
        make("3", 1, "  IBM"),
        make("4", 1, "Infosys"),
        make("5", 1, None),
        make("6", 1, "   "),
    ]
    distinct, top = employer_counts(postings)
    assert distinct == 2
    assert top[0].name == "IBM"  # The most common spelling is shown.
    assert top[0].count == 3 and top[0].posting_ids == ["1", "2", "3"]
    assert top[1].name == "Infosys" and top[1].count == 1


def test_top_five_by_count_with_ties_broken_by_name() -> None:
    companies = ["Zeta", "Zeta", "Alpha", "Beta", "Gamma", "Delta", "Epsilon"]
    postings = [make(str(i), 1, name) for i, name in enumerate(companies)]
    distinct, top = employer_counts(postings, top=5)
    assert distinct == 6
    assert [e.name for e in top] == ["Zeta", "Alpha", "Beta", "Delta", "Epsilon"]


def test_no_postings_gives_no_employers() -> None:
    assert employer_counts([]) == (0, [])


def test_a_legal_form_does_not_make_a_different_employer() -> None:
    names = [
        "Oracle",
        "Oracle Corporation",
        "ORACLE, Inc.",
        "Tata Consultancy Services Ltd",
        "Tata Consultancy Services",
        "Group",
    ]
    postings = [make(f"p{i}", 1, name) for i, name in enumerate(names)]
    distinct, top = employer_counts(postings)
    assert distinct == 3  # Oracle, Tata Consultancy Services, and "Group" kept whole.
    assert top[0].count == 3 and top[0].name == "Oracle"
