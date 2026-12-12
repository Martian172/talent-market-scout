"""Render a MarketBrief as Markdown, from the same object as the JSON.

Both outputs come from one MarketBrief, so the Markdown can never say something the JSON
does not.
"""

from __future__ import annotations

from scout.config import LEAD_SKILL_MIN_POSTINGS
from scout.schemas import MarketBrief


def _cell(text: str) -> str:
    """Table cells cannot hold a pipe or a line break."""
    return " ".join(text.replace("|", "/").split())


def to_markdown(brief: MarketBrief) -> str:
    rec = brief.recommendations
    notes = brief.run_notes
    lines = [
        f"# Market brief: {brief.role}, {brief.location}",
        "",
        f"_Generated {brief.generated_at:%Y-%m-%d %H:%M} UTC_",
        "",
        "## Summary",
        "",
        brief.summary,
        "",
        "## Insights",
        "",
    ]
    if brief.insights:
        lines += [
            "| Dimension | Finding | Confidence | Evidence (postings) |",
            "| --- | --- | --- | --- |",
        ]
        lines += [
            f"| {i.dimension.title()} | {_cell(i.finding)} | {i.confidence} | {i.evidence_count} |"
            for i in brief.insights
        ]
    else:
        lines.append("No insights: no relevant postings were found.")
    band = rec.salary_band
    lines += [
        "",
        "## Recommendations",
        "",
        f"- **Job title:** {rec.job_title}",
        "- **Salary band:** "
        + (
            f"{band.currency} {band.low:,.0f} to {band.high:,.0f} ({band.period}, middle 50% "
            "of disclosed salaries)"
            if band
            else "not enough disclosed salaries to suggest one"
        ),
        "- **Lead skills:** "
        + (", ".join(rec.lead_skills) or f"no skill named in {LEAD_SKILL_MIN_POSTINGS}+ postings"),
        "",
        "## Hiring outlook",
        "",
        f"**{brief.hiring_outlook.label}**: {brief.hiring_outlook.reason}",
        "",
        "## Run notes",
        "",
        f"- Postings fetched: {notes.postings_fetched}",
        f"- Postings analysed: {notes.postings_analysed}",
        f"- Broadening retries used: {notes.retries_used}",
        "",
        "### Questions and answers",
        "",
    ]
    lines += [
        f"- {qa.question} **{qa.answer}**" + (" (default applied)" if qa.used_default else "")
        for qa in notes.questions_and_answers
    ] or ["- None: the request was clear."]
    lines += ["", "### Assumptions", ""]
    lines += [f"- {a}" for a in notes.assumptions] or ["- None."]
    lines += ["", "### Errors", ""]
    lines += [f"- {e}" for e in notes.errors] or ["- None."]
    return "\n".join(lines) + "\n"
