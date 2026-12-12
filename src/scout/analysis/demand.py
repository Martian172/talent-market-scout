"""Demand and volume: posting counts, recency and top employers."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from datetime import datetime, timedelta
from typing import NamedTuple

from scout.schemas import EmployerCount, Posting

TOP_EMPLOYERS = 5


class Recency(NamedTuple):
    """Shares of postings by age; the first three overlap (7 days is within 14)."""

    last_7_days: float
    last_14_days: float
    last_30_days: float
    older_than_30_days: float


def recency_shares(postings: Iterable[Posting], now: datetime) -> Recency:
    """How fresh the postings are. A date slightly in the future counts as new."""
    ages = [now - p.created for p in postings]
    if not ages:
        return Recency(0.0, 0.0, 0.0, 0.0)

    def share(days: int) -> float:
        return sum(1 for age in ages if age <= timedelta(days=days)) / len(ages)

    within_30 = share(30)
    return Recency(share(7), share(14), within_30, 1 - within_30)


def share_older_than(postings: Iterable[Posting], now: datetime, days: int) -> float:
    """Share of postings created more than `days` days before now."""
    ages = [now - p.created for p in postings]
    return sum(1 for age in ages if age > timedelta(days=days)) / len(ages) if ages else 0.0


# Legal-form words that do not make a different employer: "Oracle" and "Oracle
# Corporation" post the same jobs. Only trailing words are dropped, never the whole name.
_LEGAL_SUFFIXES = {
    "corporation",
    "corp",
    "incorporated",
    "inc",
    "limited",
    "ltd",
    "llc",
    "llp",
    "plc",
    "co",
    "company",
    "gmbh",
    "ag",
    "pvt",
    "private",
    "pty",
    "sa",
    "bv",
    "group",
}


def _employer_key(name: str | None) -> str:
    """Case, spacing, punctuation and a trailing legal form do not make a different
    employer: "Oracle Corporation", "ORACLE" and "Oracle, Inc." are one."""
    words = re.sub(r"[^\w&]+", " ", (name or "").casefold()).split()
    while len(words) > 1 and words[-1] in _LEGAL_SUFFIXES:
        words.pop()
    return " ".join(words)


def employer_counts(
    postings: Iterable[Posting], top: int = TOP_EMPLOYERS
) -> tuple[int, list[EmployerCount]]:
    """Distinct employers and the top ones by posting count; ties go by name."""
    ids: dict[str, list[str]] = {}
    spellings: dict[str, Counter[str]] = {}
    for posting in postings:
        key = _employer_key(posting.company)
        if not key:
            continue  # A missing name is not an employer we can count.
        ids.setdefault(key, []).append(posting.id)
        spellings.setdefault(key, Counter())[" ".join(posting.company.split())] += 1
    shown = {key: counts.most_common(1)[0][0] for key, counts in spellings.items()}
    ranked = sorted(ids, key=lambda key: (-len(ids[key]), shown[key].casefold()))
    return len(ids), [
        EmployerCount(name=shown[key], count=len(ids[key]), posting_ids=ids[key])
        for key in ranked[:top]
    ]


# Remote or home working, as job ads word it. "Hybrid" is not remote.
_REMOTE_WORK = re.compile(
    r"\b(?:remote|work(?:ing)?\s+from\s+home|wfh|home[- ]based|telecommut\w*|"
    r"anywhere\s+in\s+\w+)\b",
    re.IGNORECASE,
)


def remote_postings(postings: Iterable[Posting]) -> list[str]:
    """Ids of postings whose title or snippet mentions remote work. A text match, so it
    misses ads that say nothing in the 500-character snippet: a floor, not a count."""
    return [p.id for p in postings if _REMOTE_WORK.search(f"{p.title} {p.description}")]
