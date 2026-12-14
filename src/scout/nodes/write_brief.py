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
from scout.config import (
    BRIEF_TOP_SKILL_INSIGHTS,
    LEAD_SKILL_MIN_POSTINGS,
    LEAD_SKILLS_MAX,
    LEAD_SKILLS_MIN,
)
from scout.llm import describe_error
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
from scout.tools.adzuna import SUPPORTED_COUNTRIES

_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")
# Keys without digits: a digit in a key would end up in the allowed numbers.
SKILL_KEYS = ("top_skill", "second_skill", "third_skill")
_DAYS = re.compile(r"\b(\d+)(?:\s+|-)days?\b", re.IGNORECASE)  # "30 days", "30-day"
# An amount next to a currency code or sign must be one of the money values in the facts.
_MONEY = re.compile(r"(?:\b[A-Z]{3}\b|[$₹£€])\s?(\d[\d,]*(?:\.\d+)?)")
_SCALED = re.compile(
    r"\d[\d,.]*\s?(?:k|m|mn|bn|l|lpa|lakhs?|crores?|million|billion)\b", re.IGNORECASE
)
# Words that state a number or a claim the facts never give. Fine when the facts use them
# (a role called "Growth Manager"). "one" is left out: "one of the most requested" is fine.
_UNSUPPORTED = re.compile(
    r"\b(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen"
    r"|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty"
    r"|seventy|eighty|ninety|hundreds?|thousands?|millions?|billions?|lakhs?|crores?"
    r"|dozens?|half|halves|(?:a|one|two)\s+(?:third|quarter)|thirds|quarters"
    r"|double[ds]?|triple[ds]?|halved|twice"
    r"|average|national|rising|risen|rose|growing|grew|growth|increas\w*|declin\w*"
    r"|fell|falling|dropp\w*|surg\w*|year[- ](?:over|on)[- ]year|last year)\b",
    re.IGNORECASE,
)
_ROMAN = re.compile(r"\b(?:II|III|IV|VI|VII|VIII)\b")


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


def _after_outliers(pay) -> str:
    """Why the salary count can be below the disclosed count: say it, so 16 salaries
    beside "17 postings disclose pay" is not a contradiction."""
    n = pay.outliers_removed
    return f" ({n} outlier{'s' if n != 1 else ''} removed)" if n else ""


def candidates(stats: MarketStats, *, thin_search: bool, remote: bool = False) -> list[Candidate]:
    """The insights worth reporting, with confidence decided here, never by the LLM.
    `remote` adds how many postings say they are remote, when the user asked for remote."""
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
    if remote:
        k = len(stats.remote_posting_ids)
        out.append(
            Candidate(
                key="remote_work",
                dimension="demand",
                facts=[
                    f"{k} of {n} postings mention remote or home working "
                    f"({stats.remote_share:.0%}); the search asked for remote roles"
                ],
                template=(
                    f"{k} of {n} postings mention remote or home working "
                    f"({stats.remote_share:.0%})."
                ),
                confidence=tag(k, stats.remote_share >= 0.5, thin_search=thin_search),
                evidence_count=k,
                posting_ids=list(stats.remote_posting_ids),
            )
        )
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
                    f"based on {k} disclosed salaries{_after_outliers(pay)}; "
                    f"{pay.disclosed_count} of {n} postings ({pay.disclosure_share:.0%}) "
                    "disclose pay",
                ],
                template=(
                    f"Median annual pay is {median}, with the middle 50% between {p25} and "
                    f"{p75}, from {k} disclosed salaries{_after_outliers(pay)}."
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
    for key, skill in zip(SKILL_KEYS, stats.skills[:BRIEF_TOP_SKILL_INSIGHTS], strict=False):
        out.append(
            Candidate(
                key=key,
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


def _value(match: str) -> float:
    return float(match.replace(",", ""))


def check_text(text: str, facts: str) -> list[str]:
    """What in one part of the draft the facts do not support, as written in the draft.

    The facts are that part's own facts, so a share copied from another insight fails.
    "N days" in the facts is a time window: it is removed from the allowed numbers, so
    "7 new postings" cannot borrow the 7 of "the last 7 days", and the same window in
    the draft is skipped.
    """
    windows = {m for m in _DAYS.findall(facts)}
    allowed = numbers_in(_DAYS.sub(" ", facts))
    money = {_value(m) for m in _MONEY.findall(facts)}
    known_words = {w.casefold() for w in _UNSUPPORTED.findall(facts)}
    scan = _DAYS.sub(lambda m: " " if m.group(1) in windows else m.group(0), text)

    bad: list[str] = []

    def flag(item: str) -> None:
        if item not in bad:
            bad.append(item)

    for match in _NUMBER.findall(scan):
        if _value(match) not in allowed:
            flag(match)
    for match in _MONEY.findall(scan):
        if _value(match) not in money:
            flag(match)
    for match in _SCALED.finditer(scan):
        flag(match.group(0))
    for word in _UNSUPPORTED.findall(scan):
        if word.casefold() not in known_words:
            flag(word)
    return bad


@dataclass
class DraftCheck:
    """Problems per part of a draft. The fixed parts (summary, title, outlook reason)
    must be clean or the draft is redone; a bad finding just falls back to its template."""

    fixed: dict[str, list[str]]
    findings: dict[str, list[str]]

    def feedback(self) -> str:
        parts = [
            f"{part}: {', '.join(bad)}" for part, bad in {**self.fixed, **self.findings}.items()
        ]
        return (
            "these are not supported by the facts for that part: " + "; ".join(parts) + ". "
            "Use only the numbers written in each part's own facts, exactly as written, and "
            "no number words, scale words or trends."
        )


def check_draft(
    draft: BriefDraft, state: ScoutState, found: list[Candidate], look: Outlook
) -> DraftCheck:
    role, where = _names(state)
    by_key = {c.key: c for c in found}
    signals = f"{look.label}; " + "; ".join(look.signals)
    headline = [c for c in found if c.key in ("demand_volume", "pay")]
    summary_facts = "; ".join([role, where, signals, *(f for c in headline for f in c.facts)])
    fixed = {
        "summary": check_text(draft.summary, summary_facts),
        "job_title": check_text(draft.job_title, role)
        + [r for r in _ROMAN.findall(draft.job_title) if r not in _ROMAN.findall(role)],
        "outlook_reason": check_text(draft.outlook_reason, signals),
    }
    findings = {
        f.key: check_text(f.finding, "; ".join(by_key[f.key].facts))
        for f in draft.findings
        if f.key in by_key
    }
    return DraftCheck(
        fixed={part: bad for part, bad in fixed.items() if bad},
        findings={key: bad for key, bad in findings.items() if bad},
    )


def lead_skills(draft_skills: list[str], stats: MarketStats) -> list[str]:
    """The draft's picks that really are among the found skills, topped up with the most
    requested ones so the ad leads with 3-6 skills when there are that many."""
    # A skill seen in a single posting is an anecdote, not something to lead an ad with.
    usable = [s for s in stats.skills if s.count >= LEAD_SKILL_MIN_POSTINGS]
    known = {s.skill.casefold(): s.skill for s in usable}
    picked = list(dict.fromkeys(known[s.casefold()] for s in draft_skills if s.casefold() in known))
    for skill in usable:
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
    words = {f.key: without_key(f.finding, f.key) for f in draft.findings}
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


def without_key(finding: str, key: str) -> str:
    """The model sometimes copies the insight key it was given ("top_skill: SQL is...").
    Keys are internal names, so drop one at the start and restore the capital."""
    text = re.sub(rf"^\s*{re.escape(key)}\s*[:\-]\s*", "", finding, flags=re.IGNORECASE)
    return text[:1].upper() + text[1:] if text else finding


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


def why_empty(state: ScoutState) -> tuple[str, str]:
    """(what happened, what to try) for a run with no postings. Each case says what really
    happened: a blocked search did not broaden, so it must not claim it did."""
    plan = state.get("search_plan")
    request = state.get("request")
    stopped = state.get("search_stopped", "")
    if stopped == "unsupported_country":
        supported = ", ".join(sorted(SUPPORTED_COUNTRIES))
        country = (plan.country_code if plan else None) or (
            request.country_code if request else None
        )
        place = f"country '{country}'" if country else f"'{request.location if request else ''}'"
        return (
            f"The jobs API (Adzuna) has no job data for {place}, so no search was made; this "
            "is a gap in the data source, not evidence about the market.",
            f"Pick a location in a covered country ({supported}).",
        )
    if stopped in ("auth", "config"):
        problem = "rejected the API keys" if stopped == "auth" else "has no API keys set"
        return (
            f"The jobs API {problem}, so no postings could be fetched.",
            "Check ADZUNA_APP_ID and ADZUNA_APP_KEY in .env, then run again.",
        )
    if plan is None:
        return "No search was run, so there are no postings.", "Run again with a clear request."
    if stopped == "budget":
        return (
            "The per-run call budget ran out before any relevant postings were found.",
            "Raise MAX_API_CALLS_PER_RUN or narrow the request, then run again.",
        )
    attempts = state.get("fetch_attempt", 0)
    tried = f"even after broadening the search {attempts} times" if attempts else "in the search"
    return (
        f"No relevant postings were found, {tried}.",
        "Try a wider location, a more common job title, or older postings, then run again.",
    )


def empty_brief(state: ScoutState, stats: MarketStats) -> MarketBrief:
    """No postings: nothing for the LLM to word, so a fixed brief that says what happened
    and what to try. The outlook must be one of the three labels; Hard to fill is the
    honest one when there is no evidence, and its reason says why."""
    role, where = _names(state)
    plain_role, plain_where = _plain(role), _plain(where)
    happened, advice = why_empty(state)
    return MarketBrief(
        role=role,
        location=where,
        generated_at=datetime.now(UTC),
        summary=f"No postings for {plain_role} in {plain_where} could be analysed. {happened} "
        + advice,
        insights=[],
        recommendations=Recommendations(job_title=role, salary_band=None, lead_skills=[]),
        hiring_outlook=HiringOutlook(label="Hard to fill", reason=happened),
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

    plan = state.get("search_plan")
    errors: list[str] = []
    assumptions: list[str] = []
    short_after_check = bool(
        state.get("coverage_ok", True) and plan and stats.relevant_postings < plan.min_relevant
    )
    if short_after_check:
        assumptions.append(
            f"After the batch model's relevance check only {stats.relevant_postings} "
            f"postings remain, fewer than the {plan.min_relevant} wanted; every insight is "
            "marked Low."
        )
        state = {**state, "assumptions": [*state.get("assumptions", []), *assumptions]}
    thin = not state.get("coverage_ok", True) or short_after_check
    look = outlook(
        stats, retries_used=state.get("fetch_attempt", 0), short_after_check=short_after_check
    )
    request = state.get("request")
    remote = bool(request and request.work_mode == "remote")
    found = candidates(stats, thin_search=thin, remote=remote)
    facts = facts_text(state, stats, found, look)

    feedback: str | None = None
    for _attempt in range(2):  # The first try, then one retry told what was wrong.
        try:
            draft = llm_calls.write_brief(facts, feedback)
        except Exception as exc:
            errors.append(
                f"write_brief: the LLM failed ({describe_error(exc)}); "
                "built the brief from rules instead."
            )
            break
        check = check_draft(draft, state, found, look)
        if not check.fixed:
            if check.findings:
                keep = [f for f in draft.findings if f.key not in check.findings]
                draft = draft.model_copy(update={"findings": keep})
                errors.append(
                    "write_brief: the LLM's wording of "
                    + ", ".join(sorted(check.findings))
                    + " was not supported by its facts; used the plain template instead."
                )
            brief = assemble(state, stats, found, look, draft, errors)
            return {"brief": brief, "errors": errors, "assumptions": assumptions}
        feedback = check.feedback()
    else:
        errors.append(
            "write_brief: the LLM's draft used numbers or claims not in the computed stats "
            "twice; built the brief from rules instead."
        )
    brief = assemble(state, stats, found, look, rule_draft(state, stats, found, look), errors)
    return {"brief": brief, "errors": errors, "assumptions": assumptions}
