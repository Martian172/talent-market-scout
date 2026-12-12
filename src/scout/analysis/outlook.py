"""Rule-based hiring outlook label from demand signals.

Job postings show demand, not supply: nobody publishes how many candidates exist. So
each rule reads a demand signal as a hint about how hard the role is to fill, and the
brief says so. Rules are checked in order, so exactly one label is returned.

1. Hard to fill: postings are piling up (40%+ older than 21 days), or the role is rare
   (under 15 relevant postings even after broadening), or nothing was found at all.
2. Competitive: many employers (15+) are hiring right now (50%+ posted in 14 days).
3. Favourable: neither; standard pay and a normal ad should work.
"""

from __future__ import annotations

from typing import NamedTuple

from scout.config import (
    COMPETITIVE_MIN_EMPLOYERS,
    COMPETITIVE_RECENT_DAYS,
    COMPETITIVE_RECENT_SHARE,
    NICHE_MAX_POSTINGS,
    STALE_DAYS,
    STALE_SHARE,
)
from scout.schemas import MarketStats, OutlookLabel


class Outlook(NamedTuple):
    """The label and the signals behind it, in words with their numbers."""

    label: OutlookLabel
    signals: list[str]


def outlook(stats: MarketStats, *, retries_used: int) -> Outlook:
    """retries_used is how many broadened searches ran (0-2)."""
    n = stats.relevant_postings
    stale_share = stats.share_stale
    if n == 0:
        return Outlook("Hard to fill", ["no relevant postings were found, even after broadening"])

    hard: list[str] = []
    if stale_share >= STALE_SHARE:
        hard.append(
            f"{stale_share:.0%} of postings are over {STALE_DAYS} days old, so roles are "
            "staying open"
        )
    if n < NICHE_MAX_POSTINGS and retries_used > 0:
        hard.append(
            f"only {n} relevant postings even after {retries_used} broadened searches, a rare role"
        )
    if hard:
        return Outlook("Hard to fill", hard)

    recent = stats.share_last_14_days
    if stats.distinct_employers >= COMPETITIVE_MIN_EMPLOYERS and recent >= COMPETITIVE_RECENT_SHARE:
        return Outlook(
            "Competitive",
            [
                f"{stats.distinct_employers} employers are hiring",
                f"{recent:.0%} of postings are from the last {COMPETITIVE_RECENT_DAYS} days",
            ],
        )
    return Outlook(
        "Favourable",
        [
            f"{stats.distinct_employers} employers are hiring",
            f"{recent:.0%} of postings are from the last {COMPETITIVE_RECENT_DAYS} days",
            f"{stale_share:.0%} are over {STALE_DAYS} days old",
        ],
    )
