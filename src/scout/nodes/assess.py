"""assess: decide whether the request is clear, with cheap rules first, then the LLM.

Rules catch the cases we know are ambiguous for certain, so the pause never depends on
the model noticing them. The LLM catches the rest and writes better-worded questions.
"""

from __future__ import annotations

from dataclasses import dataclass

from scout import llm_calls
from scout.llm import describe_error
from scout.schemas import ClarifyQuestion, ClarityAssessment, HiringRequest, QuestionField
from scout.state import ScoutState
from scout.tools.adzuna import SUPPORTED_COUNTRIES, US_STATES

MAX_QUESTIONS = 3

# One-word roles that cover very different jobs, with the default to use if the answer
# is vague. The default is the most common reading in job-ad volume.
AMBIGUOUS_ROLES: dict[str, str] = {
    "engineer": "Software Engineer",
    "developer": "Software Developer",
    "analyst": "Data Analyst",
    "manager": "Project Manager",
    "consultant": "Management Consultant",
    "designer": "UX Designer",
    "scientist": "Data Scientist",
    "architect": "Solutions Architect",
    "administrator": "System Administrator",
    "specialist": "Marketing Specialist",
    "associate": "Sales Associate",
    "technician": "IT Technician",
    "officer": "Operations Officer",
    "executive": "Sales Executive",
    "coordinator": "Project Coordinator",
}
_COUNTRY_WORDS = {"usa", "us", "united states", "america"}


@dataclass(frozen=True)
class RuleFinding:
    """One certain ambiguity: what is wrong, the question to ask, and its default."""

    issue: str
    question: str
    default: str
    field: QuestionField = "other"  # The request field the answer fills.


def _plain(text: str | None) -> str:
    return " ".join("".join(c if c.isalnum() else " " for c in (text or "").casefold()).split())


def _us_state_only(location: str | None) -> str | None:
    """The state name if the location is a US state with no city, e.g. "Texas, USA"."""
    parts = [_plain(part) for part in (location or "").split(",")]
    parts = [p for p in parts if p and p not in _COUNTRY_WORDS]
    if len(parts) == 1 and parts[0] in US_STATES:
        return parts[0].title()
    return None


def rule_findings(request: HiringRequest) -> list[RuleFinding]:
    """Checks that need no model: missing fields, one-word roles, a bare US state, and
    countries Adzuna has no data for."""
    findings: list[RuleFinding] = []
    role = (request.role or "").strip()
    if not role:
        findings.append(
            RuleFinding("No role given.", "Which role are you hiring for?", "Data Analyst", "role")
        )
    elif _plain(role) in AMBIGUOUS_ROLES:
        word = _plain(role)
        findings.append(
            RuleFinding(
                f"'{role}' could mean several different jobs.",
                f"Which kind of {word}? For example: " + ", ".join(_examples(word)) + ".",
                AMBIGUOUS_ROLES[word],
                "role",
            )
        )

    if not (request.location or "").strip() and request.work_mode == "remote":
        findings.append(
            RuleFinding(
                "Remote work with no country: the jobs API searches one country at a time.",
                "Which country should the remote roles be based in?",
                "United States",
                "location",
            )
        )
    elif not (request.location or "").strip():
        findings.append(
            RuleFinding(
                "No location given.",
                "Which city or country should I search?",
                "Bangalore, India",
                "location",
            )
        )
    elif state := _us_state_only(request.location):
        findings.append(
            RuleFinding(
                f"'{state}' is a whole state; the user may mean one city.",
                f"All of {state}, or one city in {state}?",
                f"All of {state}",
                "location",
            )
        )
    elif not request.country_code:
        findings.append(
            RuleFinding(
                f"Could not tell which country '{request.location}' is in.",
                f"Which country is {request.location} in?",
                f"Keep '{request.location}' as given",
                "country",
            )
        )
    elif request.country_code not in SUPPORTED_COUNTRIES:
        findings.append(
            RuleFinding(
                f"Adzuna has no job data for country '{request.country_code}'.",
                "There is no job data for that country. Which other country should I "
                "search instead (for example the UK, US or India)?",
                f"Keep '{request.location}'; the brief will explain the missing data",
                "location",
            )
        )
    return findings[:MAX_QUESTIONS]


def _examples(word: str) -> list[str]:
    examples = {
        "engineer": ["software", "civil", "mechanical", "electrical"],
        "developer": ["software", "web", "mobile", "game"],
        "analyst": ["data", "business", "financial", "security"],
        "manager": ["project", "product", "sales", "operations"],
        "scientist": ["data", "research", "clinical"],
        "designer": ["UX", "graphic", "interior", "fashion"],
    }
    return examples.get(word, ["the field or speciality"])


def from_rules(findings: list[RuleFinding]) -> ClarityAssessment:
    """A ClarityAssessment built from rule findings alone (also the LLM-failure fallback)."""
    if not findings:
        return ClarityAssessment(is_clear=True)
    return ClarityAssessment(
        is_clear=False,
        ambiguities=[f.issue for f in findings],
        questions=[
            ClarifyQuestion(question=f.question, default=f.default, field=f.field) for f in findings
        ],
    )


def assess(state: ScoutState) -> dict:
    """Rules first, then the LLM. Rules can make a request unclear; the LLM cannot make a
    rule-flagged request clear, because the rules only fire on certain ambiguity."""
    request = state["request"]
    findings = rule_findings(request)
    errors: list[str] = []
    try:
        clarity = llm_calls.assess_clarity(request, [f.issue for f in findings])
    except Exception as exc:
        errors.append(
            f"assess: the LLM clarity check failed ({describe_error(exc)}); used rule checks only."
        )
        clarity = from_rules(findings)
    else:
        if clarity.is_clear and findings:
            clarity = from_rules(findings)  # The model missed a certain ambiguity.
    return {"clarity": clarity, "errors": errors}
