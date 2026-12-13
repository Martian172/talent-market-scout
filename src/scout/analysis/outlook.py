"""Rule-based hiring outlook label from demand signals.

Job postings show demand, not supply: nobody publishes how many candidates exist. So
each rule reads a demand signal as a hint about how hard the role is to fill, and the
brief says so. Rules are checked in order, so exactly one label is returned.

1. Hard to fill: postings are piling up (40%+ older than 21 days), or the role is rare
   (under 15 relevant postings even after broadening, or after the batch model's
   relevance check left too few), or nothing was found at all.
2. Competitive: many employers (15+) are hiring right now (50%+ posted in 14 days).
3. Favourable: neither; standard pay and a normal ad should work.

Both time signals are measured only over postings from the last 30 days. A broadened
search reaches back 60 days, and its older postings would otherwise look like roles
staying open (a steady flow over 60 days has about 65% older than 21 days) and would
dilute the 14-day share, so the label would depend on how far we searched, not on the
market. Over 30 days a steady flow gives about 30% stale and 47% recent.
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


def window_shares(stats: MarketStats) -> tuple[float, float]:
    """(stale, recent) among postings from the last 30 days: older than STALE_DAYS, and
    from the last COMPETITIVE_RECENT_DAYS. Both are 0 when none is that new."""
    in_window = stats.share_last_30_days
    if in_window <= 0:
        return 0.0, 0.0
    stale = max(stats.share_stale - stats.share_older_than_30_days, 0.0) / in_window
    return min(stale, 1.0), min(stats.share_last_14_days / in_window, 1.0)


def outlook(stats: MarketStats, *, retries_used: int, short_after_check: bool = False) -> Outlook:
    """retries_used is how many broadened searches ran (0-2). short_after_check is True
    when the search found enough postings but the relevance check left too few: broad
    title variants filled the count, so few postings is a real signal there too."""
    n = stats.relevant_postings
    stale_share, recent = window_shares(stats)
    if n == 0:
        return Outlook("Hard to fill", ["no relevant postings were found, even after broadening"])

    hard: list[str] = []
    if stale_share >= STALE_SHARE:
        hard.append(
            f"of the postings from the last 30 days, {stale_share:.0%} are over "
            f"{STALE_DAYS} days old, so roles are staying open"
        )
    if n < NICHE_MAX_POSTINGS and retries_used > 0:
        hard.append(
            f"only {n} relevant postings even after broadening the search "
            f"{'once' if retries_used == 1 else f'{retries_used} times'}, a rare role"
        )
    elif n < NICHE_MAX_POSTINGS and short_after_check:
        hard.append(
            f"only {n} postings are this role once off-target ones are removed, a rare role"
        )
    if hard:
        return Outlook("Hard to fill", hard)

    if stats.distinct_employers >= COMPETITIVE_MIN_EMPLOYERS and recent >= COMPETITIVE_RECENT_SHARE:
        return Outlook(
            "Competitive",
            [
                f"{stats.distinct_employers} employers are hiring",
                f"of the postings from the last 30 days, {recent:.0%} were posted in the "
                f"last {COMPETITIVE_RECENT_DAYS} days",
            ],
        )
    return Outlook(
        "Favourable",
        [
            f"{stats.distinct_employers} employers are hiring",
            f"of the postings from the last 30 days, {recent:.0%} were posted in the "
            f"last {COMPETITIVE_RECENT_DAYS} days",
            f"{stale_share:.0%} are over {STALE_DAYS} days old",
        ],
    )
