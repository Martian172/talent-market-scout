"""Write-brief node: produce the structured MarketBrief from computed stats.

Who does what:
- Code picks the insights, computes their confidence, evidence counts and posting ids,
  the salary band and the outlook label, and writes each insight's facts as text.
- The LLM only words them (BriefDraft). Every number it writes must appear in the facts;
  if not, it gets one retry told which numbers were wrong, then a rule-only brief is
  built from templates, so a run never ends without a brief.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import UTC, datetime

from scout import llm_calls
from scout.analysis.confidence import (
    demand_confidence,
    pay_confidence,
    skill_confidence,
    tag,
)
from scout.analysis.outlook import Outlook, outlook
from scout.config import BRIEF_TOP_SKILL_INSIGHTS, LEAD_SKILLS_MAX, LEAD_SKILLS_MIN
from scout.schemas import (
    BriefDraft,
    Confidence,
    Dimension,
    HiringOutlook,
    Insight,
    MarketBrief,
    MarketStats,
    Recommendations,
    RunNotes,
    SalaryBand,
)
from scout.state import ScoutState

_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


@dataclass
class Candidate:
    """One insight before wording: everything except the sentence is final."""

    key: str
    dimension: Dimension
    facts: list[str]
    template: str  # The sentence used when the LLM's wording cannot be used.
    confidence: Confidence
    evidence_count: int
    posting_ids: list[str] = field(default_factory=list)


# --- Facts and candidates -------------------------------------------------------------


def _money(currency: str, value: float) -> str:
    return f"{currency} {value:,.0f}"


def candidates(stats: MarketStats, *, thin_search: bool) -> list[Candidate]:
    """The insights worth reporting, with confidence decided here, never by the LLM."""
    n = stats.relevant_postings
    out = [
        Candidate(
            key="demand_volume",
            dimension="demand",
            facts=[
                f"{n} relevant postings from {stats.distinct_employers} employers",
                f"{stats.share_last_7_days:.0%} posted in the last 7 days, "
                f"{stats.share_last_14_days:.0%} in the last 14 days, "
                f"{stats.share_last_30_days:.0%} in the last 30 days",
            ],
            template=(
                f"{n} relevant postings from {stats.distinct_employers} employers, "
                f"{stats.share_last_14_days:.0%} of them posted in the last 14 days."
            ),
            confidence=demand_confidence(n, thin_search=thin_search),
            evidence_count=n,
            posting_ids=list(stats.posting_ids),
        )
    ]
    if stats.top_employers:
        listed = ", ".join(f"{e.name} ({e.count} postings)" for e in stats.top_employers)
        ids = [pid for e in stats.top_employers for pid in e.posting_ids]
        out.append(
            Candidate(
                key="top_employers",
                dimension="demand",
                facts=[f"most active employers: {listed}"],
                template=f"The most active employers are {listed}.",
                confidence=tag(len(ids), True, thin_search=thin_search),
                evidence_count=len(ids),
                posting_ids=ids,
            )
        )
    pay = stats.salary
    if pay is not None:
        k = len(pay.posting_ids)
        median, p25, p75 = (_money(pay.currency, v) for v in (pay.median, pay.p25, pay.p75))
        out.append(
            Candidate(
                key="pay",
                dimension="compensation",
                facts=[
                    f"median annual pay {median}",
                    f"middle 50% from {p25} to {p75} a year",
                    f"based on {k} disclosed salaries; {pay.disclosure_share:.0%} of "
                    "postings disclose pay",
                ],
                template=(
                    f"Median annual pay is {median}, with the middle 50% between {p25} and "
                    f"{p75}, from {k} disclosed salaries."
                ),
                confidence=pay_confidence(pay, thin_search=thin_search),
                evidence_count=k,
                posting_ids=list(pay.posting_ids),
            )
        )
    else:
        out.append(
            Candidate(
                key="pay",
                dimension="compensation",
                facts=[f"none of the {n} relevant postings gives a usable, disclosed salary"],
                template=f"None of the {n} relevant postings gives a usable, disclosed salary.",
                confidence="Low",
                evidence_count=0,
            )
        )
    for rank, skill in enumerate(stats.skills[:BRIEF_TOP_SKILL_INSIGHTS], start=1):
        out.append(
            Candidate(
                key=f"skill_{rank}",
                dimension="skills",
                facts=[
                    f"{skill.skill} is asked for in {skill.count} of {n} postings"
                    f" ({skill.share:.0%})"
                ],
                template=(
                    f"{skill.skill} is asked for in {skill.count} of {n} postings "
                    f"({skill.share:.0%})."
                ),
                confidence=skill_confidence(skill, thin_search=thin_search),
                evidence_count=skill.count,
                posting_ids=list(skill.posting_ids),
            )
        )
    if not stats.skills:
        out.append(
            Candidate(
                key="skills_missing",
                dimension="skills",
                facts=["no skills are named in the description snippets of any posting"],
                template="No skills are named in the description snippets of any posting.",
                confidence="Low",
                evidence_count=0,
            )
        )
    return out


def facts_text(state: ScoutState, stats: MarketStats, found: list[Candidate], look: Outlook) -> str:
    """Everything the LLM may use, as plain text. Its numbers are the allowed numbers."""
    request = state.get("request")
    role = (request.role if request else None) or "the role"
    where = (request.location if request else None) or "the searched area"
    lines = [
        f"Role: {role}",
        f"Location: {where}",
        f"Hiring outlook: {look.label}",
        "Outlook signals: " + "; ".join(look.signals),
        "",
        "Insights to write:",
    ]
    lines += [f"- {c.key}: " + "; ".join(c.facts) for c in found]
    if stats.skills:
        skill_list = ", ".join(f"{s.skill} ({s.share:.0%})" for s in stats.skills[:12])
        lines += ["", f"Skills found, most requested first: {skill_list}"]
    else:
        lines += ["", "Skills found: none"]
    thin = not state.get("coverage_ok", True)
    lines += [
        "",
        "Run notes:",
        f"- broadened searches used: {state.get('fetch_attempt', 0)}",
        f"- the search came back short of the postings wanted: {'yes' if thin else 'no'}",
    ]
    lines += [f"- assumption: {a}" for a in state.get("assumptions", [])]
    return "\n".join(lines)


# --- Checking the LLM's draft -------------------------------------------------------------


def numbers_in(text: str) -> set[float]:
    """Every number in a text, commas removed: "1,275,000" and "34%" give 1275000 and 34."""
    return {float(match.replace(",", "")) for match in _NUMBER.findall(text)}


def wrong_numbers(draft: BriefDraft, allowed: set[float]) -> list[str]:
    """Numbers in the draft's text that are not in the facts, as written in the draft."""
    texts = [draft.summary, draft.job_title, draft.outlook_reason]
    texts += [f.finding for f in draft.findings]
    bad: list[str] = []
    for text in texts:
        for match in _NUMBER.findall(text):
            if float(match.replace(",", "")) not in allowed and match not in bad:
                bad.append(match)
    return bad


def lead_skills(draft_skills: list[str], stats: MarketStats) -> list[str]:
    """The draft's picks that really are among the found skills, topped up with the most
    requested ones so the ad leads with 3-6 skills when there are that many."""
    known = {s.skill.casefold(): s.skill for s in stats.skills}
    picked = list(dict.fromkeys(known[s.casefold()] for s in draft_skills if s.casefold() in known))
    for skill in stats.skills:
        if len(picked) >= LEAD_SKILLS_MIN:
            break
        if skill.skill not in picked:
            picked.append(skill.skill)
    return picked[:LEAD_SKILLS_MAX]


# --- Building the brief -----------------------------------------------------------------


def _band(stats: MarketStats) -> SalaryBand | None:
    pay = stats.salary
    if pay is None:
        return None
    return SalaryBand(currency=pay.currency, period="annual", low=pay.p25, high=pay.p75)


def _run_notes(state: ScoutState, stats: MarketStats, errors: list[str]) -> RunNotes:
    return RunNotes(
        questions_and_answers=list(state.get("qa_log", [])),
        postings_fetched=state.get("fetched_count", 0),
        postings_analysed=stats.relevant_postings,
        retries_used=min(state.get("fetch_attempt", 0), 2),
        assumptions=list(state.get("assumptions", [])),
        errors=list(state.get("errors", [])) + errors,
    )


def _names(state: ScoutState) -> tuple[str, str]:
    request = state.get("request")
    plan = state.get("search_plan")
    role = (request.role if request else None) or (
        plan.title_variants[0].title() if plan else "Unknown role"
    )
    where = (request.location if request else None) or (plan.where if plan else None)
    return role, where or "Not specified"


def assemble(
    state: ScoutState,
    stats: MarketStats,
    found: list[Candidate],
    look: Outlook,
    draft: BriefDraft,
    errors: list[str],
) -> MarketBrief:
    """The LLM's words on the code's numbers. A finding the draft skipped uses its template."""
    role, where = _names(state)
    words = {f.key: f.finding for f in draft.findings}
    return MarketBrief(
        role=role,
        location=where,
        generated_at=datetime.now(UTC),
        summary=draft.summary,
        insights=[
            Insight(
                dimension=c.dimension,
                finding=words.get(c.key) or c.template,
                confidence=c.confidence,
                evidence_count=c.evidence_count,
                posting_ids=c.posting_ids,
            )
            for c in found
        ],
        recommendations=Recommendations(
            job_title=draft.job_title,
            salary_band=_band(stats),
            lead_skills=lead_skills(draft.lead_skills, stats),
        ),
        hiring_outlook=HiringOutlook(label=look.label, reason=draft.outlook_reason),
        run_notes=_run_notes(state, stats, errors),
    )


def _plain(name: str) -> str:
    """A name safe inside a summary: "Sr. Analyst" or "St. Louis" would otherwise read as
    an extra sentence and break the 2-3 sentence rule."""
    return re.sub(r"[.!?]+(?=\s|$)", "", name).strip()


def rule_draft(
    state: ScoutState, stats: MarketStats, found: list[Candidate], look: Outlook
) -> BriefDraft:
    """The brief's words from templates only: used when the LLM fails or keeps getting
    numbers wrong. Plain, but every number is right."""
    role, where = (_plain(name) for name in _names(state))
    n = stats.relevant_postings
    pay = stats.salary
    pay_sentence = (
        f"Median annual pay is {_money(pay.currency, pay.median)}, from "
        f"{len(pay.posting_ids)} disclosed salaries."
        if pay
        else "Too few postings disclose pay to give a salary range."
    )
    summary = (
        f"There are {n} relevant {role} postings in {where} from "
        f"{stats.distinct_employers} employers. {pay_sentence} "
        f"The hiring outlook is {look.label}."
    )
    reason = "; ".join(look.signals)
    return BriefDraft(
        summary=summary,
        findings=[],
        job_title=role,
        lead_skills=[s.skill for s in stats.skills[:LEAD_SKILLS_MAX]],
        outlook_reason=reason[:1].upper() + reason[1:] + ".",
    )


def empty_brief(state: ScoutState, stats: MarketStats) -> MarketBrief:
    """No postings: nothing for the LLM to word, so a fixed brief that says what to try."""
    role, where = _names(state)
    plain_role, plain_where = _plain(role), _plain(where)
    return MarketBrief(
        role=role,
        location=where,
        generated_at=datetime.now(UTC),
        summary=(
            f"No relevant postings for {plain_role} in {plain_where} were found, even after "
            "broadening "
            "the search. Try a wider location, a more common job title, or older postings, "
            "then run again."
        ),
        insights=[],
        recommendations=Recommendations(job_title=role, salary_band=None, lead_skills=[]),
        hiring_outlook=HiringOutlook(
            label="Hard to fill",
            reason="No relevant postings were found, even after broadening the search.",
        ),
        run_notes=_run_notes(state, stats, []),
    )


# --- The node -----------------------------------------------------------------------------


def write_brief(state: ScoutState) -> dict:
    stats = state.get("stats") or MarketStats(
        relevant_postings=0,
        share_last_7_days=0,
        share_last_14_days=0,
        share_last_30_days=0,
        distinct_employers=0,
    )
    if stats.relevant_postings == 0:
        return {"brief": empty_brief(state, stats)}

    thin = not state.get("coverage_ok", True)
    look = outlook(stats, retries_used=state.get("fetch_attempt", 0))
    found = candidates(stats, thin_search=thin)
    facts = facts_text(state, stats, found, look)
    allowed = numbers_in(facts)

    errors: list[str] = []
    feedback: str | None = None
    for _attempt in range(2):  # The first try, then one retry told what was wrong.
        try:
            draft = llm_calls.write_brief(facts, feedback)
        except Exception as exc:
            errors.append(
                f"write_brief: the LLM failed ({type(exc).__name__}); "
                "built the brief from rules instead."
            )
            break
        bad = wrong_numbers(draft, allowed)
        if not bad:
            brief = assemble(state, stats, found, look, draft, errors)
            return {"brief": brief, "errors": errors}
        feedback = (
            f"these numbers are not in the facts: {', '.join(bad)}. Use only numbers "
            "written in the facts, exactly as written."
        )
    else:
        errors.append(
            "write_brief: the LLM's draft used numbers not in the computed stats twice; "
            "built the brief from rules instead."
        )
    brief = assemble(state, stats, found, look, rule_draft(state, stats, found, look), errors)
    return {"brief": brief, "errors": errors}
