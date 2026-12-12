"""Rule-based confidence tags for each insight.

The assessment asks for High (strong, consistent evidence; safe to share), Medium
(partial or mixed; share with a caveat) and Low (thin; directional only), with thresholds
we set and justify. The tag needs two things: enough postings, and a signal that agrees
with itself.

- 30 postings for High: below about 30 values, a median or a share moves a lot when a
  handful of postings change, so a finding is not yet "safe to share".
- 10 postings for Medium: enough to show a direction, too few to quote a precise figure.
- Pay needs 20 salaries for High, not 30: disclosed salaries are rare (6-12% of Indian
  postings), and 20 values already give a stable median. It also needs the middle 50%
  (p25 to p75) to be narrower than half the median; a wider spread means the market has
  no single going rate, which is a mixed signal.
- A skill is a consistent signal at 40% of postings: asked for by a large minority of
  employers, so a job ad should lead with it.
- If the search ended with too few postings even after its retries, every tag is capped
  at Low: the evidence is thin by definition.
"""

from __future__ import annotations

from scout.config import (
    HIGH_MAX_IQR_SPREAD,
    HIGH_MIN_DISCLOSED_SALARIES,
    HIGH_MIN_POSTINGS,
    HIGH_MIN_SKILL_SHARE,
    MEDIUM_MIN_POSTINGS,
)
from scout.schemas import Confidence, SalaryStats, SkillCount


def tag(
    evidence_count: int,
    consistent: bool,
    *,
    high_min: int = HIGH_MIN_POSTINGS,
    medium_min: int = MEDIUM_MIN_POSTINGS,
    thin_search: bool = False,
) -> Confidence:
    """High needs high_min postings and a consistent signal; Medium needs medium_min
    (a mixed signal on plenty of postings is also Medium); anything less is Low."""
    if thin_search or evidence_count < medium_min:
        return "Low"
    if evidence_count >= high_min and consistent:
        return "High"
    return "Medium"


def demand_confidence(relevant_postings: int, *, thin_search: bool = False) -> Confidence:
    """A count of postings is its own evidence; there is no second signal to disagree."""
    return tag(relevant_postings, True, thin_search=thin_search)


def pay_spread(salary: SalaryStats) -> float:
    """Width of the middle 50% as a share of the median: 0.5 means p75 - p25 is half of it."""
    return (salary.p75 - salary.p25) / salary.median if salary.median else float("inf")


def pay_confidence(salary: SalaryStats, *, thin_search: bool = False) -> Confidence:
    return tag(
        len(salary.posting_ids),
        pay_spread(salary) < HIGH_MAX_IQR_SPREAD,
        high_min=HIGH_MIN_DISCLOSED_SALARIES,
        thin_search=thin_search,
    )


def skill_confidence(skill: SkillCount, *, thin_search: bool = False) -> Confidence:
    """Evidence is the postings asking for the skill; consistent if it is a large share."""
    return tag(skill.count, skill.share >= HIGH_MIN_SKILL_SHARE, thin_search=thin_search)
