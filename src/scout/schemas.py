"""Pydantic models for every structured LLM output and for the final market brief."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

# Shared literal types, so the LLM can only pick from these values.
Confidence = Literal["High", "Medium", "Low"]
OutlookLabel = Literal["Favourable", "Competitive", "Hard to fill"]
PayPeriod = Literal["annual", "monthly", "hourly"]
Seniority = Literal["intern", "junior", "mid", "senior", "lead", "executive"]
WorkMode = Literal["remote", "hybrid", "onsite"]
Dimension = Literal["demand", "compensation", "skills"]

# A sentence ends with . ! or ? followed by whitespace (or the end of the text).
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_CURRENCY = r"^[A-Z]{3}$"  # ISO 4217, e.g. INR, USD
_COUNTRY = r"^[a-z]{2}$"  # Adzuna country code, e.g. in, us


def count_sentences(text: str) -> int:
    """Count sentences simply; abbreviations such as "e.g." are counted as a break."""
    return len([part for part in _SENTENCE_SPLIT.split(text.strip()) if part])


# --- Step 1: intake and clarify -------------------------------------------------------


class HiringRequest(BaseModel):
    """What the user wants to hire for. Unknown fields stay None rather than being guessed."""

    role: str | None = Field(
        default=None, description="Job role as the user said it, e.g. 'Data Analyst'."
    )
    location: str | None = Field(
        default=None, description="City, state or country as the user said it, e.g. 'Bangalore'."
    )
    country_code: str | None = Field(
        default=None,
        pattern=_COUNTRY,
        description="Two-letter lowercase Adzuna country code for the location, e.g. 'in', 'us'.",
    )
    seniority: Seniority | None = Field(
        default=None, description="Seniority level if the user gave one; otherwise null."
    )
    work_mode: WorkMode | None = Field(
        default=None, description="Remote, hybrid or onsite if the user said so; otherwise null."
    )
    currency: str | None = Field(
        default=None,
        pattern=_CURRENCY,
        description="Three-letter currency code to report pay in, e.g. 'INR'; null if not given.",
    )
    period: PayPeriod = Field(
        default="annual", description="Pay period to report salaries in; annual unless asked."
    )


QuestionField = Literal[
    "role", "location", "country", "seniority", "currency", "work_mode", "other"
]


class ClarifyQuestion(BaseModel):
    """One targeted question, with the value used if the answer is vague."""

    question: str = Field(min_length=1, description="A short, specific question for the user.")
    default: str = Field(
        min_length=1,
        description="The assumption to apply if the user's answer is vague or empty.",
    )
    field: QuestionField = Field(
        default="other",
        description="The request field the answer fills: role, location, country (the "
        "country of the given location), seniority, currency, work_mode, or other.",
    )


class ClarityAssessment(BaseModel):
    """Whether the request is clear enough to plan a search, and what to ask if not."""

    is_clear: bool = Field(description="True if the search can be planned without asking.")
    ambiguities: list[str] = Field(
        default_factory=list, description="What is unclear, one short item each."
    )
    questions: list[ClarifyQuestion] = Field(
        default_factory=list,
        description="1-3 targeted questions when the request is unclear; empty when clear.",
    )

    @model_validator(mode="after")
    def _questions_match_clarity(self) -> ClarityAssessment:
        if self.is_clear and self.questions:
            raise ValueError("a clear request must have no questions")
        if not self.is_clear and not 1 <= len(self.questions) <= 3:
            raise ValueError("an unclear request needs 1-3 questions")
        return self


class AppliedAnswers(BaseModel):
    """The request after folding in the user's answers, and which answers were too vague."""

    request: HiringRequest = Field(
        description="The hiring request updated with every usable answer; unchanged fields kept."
    )
    vague_question_numbers: list[int] = Field(
        default_factory=list,
        description="1-based numbers of the questions whose answer was vague, empty or unusable.",
    )


class QA(BaseModel):
    """One question asked and the answer given, kept for the run notes."""

    question: str = Field(description="The question shown to the user.")
    answer: str = Field(description="The user's answer, or the default that was applied.")
    used_default: bool = Field(
        default=False, description="True if the answer was vague and the default was applied."
    )
    round: int = Field(default=1, ge=1, description="Clarify round: 1 first, 2 for a follow-up.")


# --- Step 3: plan and gather ------------------------------------------------------------


class PlanDraft(BaseModel):
    """The parts of the search plan that need judgement; code fills in the numbers."""

    title_variants: list[str] = Field(
        min_length=1,
        max_length=4,
        description="2-4 job titles employers really use for this role, most common first.",
    )
    where: str | None = Field(
        default=None,
        description="City or region to search, e.g. 'Austin' or 'Texas'; null for the whole "
        "country.",
    )


class BroaderTitles(BaseModel):
    """More general titles for the same role, used when a search finds too few postings."""

    titles: list[str] = Field(
        min_length=1,
        max_length=3,
        description="1-3 broader or more common titles for the same work, lowercase.",
    )


class SearchPlan(BaseModel):
    """The search the agent will run against the jobs API."""

    title_variants: list[str] = Field(
        min_length=1,
        max_length=6,
        description="Job titles to search, e.g. 'data analyst', 'business data analyst'.",
    )
    where: str | None = Field(
        default=None, description="Location text for the search; null searches the whole country."
    )
    country_code: str = Field(pattern=_COUNTRY, description="Two-letter Adzuna country code.")
    max_days_old: int = Field(ge=1, description="Only postings newer than this many days.")
    target_postings: int = Field(ge=1, description="How many postings to aim to fetch.")
    min_relevant: int = Field(ge=1, description="Relevant postings needed to count as enough.")
    seniority: Seniority | None = Field(
        default=None, description="Seniority filter; dropped when the search is broadened."
    )
    broaden_level: int = Field(
        default=0, ge=0, le=2, description="0 for the first search; 1 or 2 after broadening."
    )
    remote: bool = Field(
        default=False, description="Remote roles only: each search adds 'remote' to the title."
    )


class Posting(BaseModel):
    """One job posting as returned by the jobs API. Kept lenient: the data is messy."""

    id: str = Field(min_length=1, description="Adzuna posting id, stable across searches.")
    title: str = Field(description="Job title as posted.")
    company: str | None = Field(default=None, description="Employer name, if given.")
    location: str | None = Field(default=None, description="Location text, if given.")
    created: datetime = Field(description="When the posting was created.")
    description: str = Field(default="", description="Description snippet, possibly truncated.")
    salary_min: float | None = Field(default=None, description="Lower salary figure, if given.")
    salary_max: float | None = Field(default=None, description="Upper salary figure, if given.")
    salary_is_predicted: bool = Field(
        default=False, description="True if the salary is Adzuna's estimate, not the employer's."
    )
    contract_type: str | None = Field(
        default=None, description="Contract type, e.g. permanent or contract."
    )
    url: str = Field(default="", description="Link to the posting.")
    source_query: str = Field(default="", description="The search title that found this posting.")


FilterReason = Literal["off_target_title", "duplicate", "model_off_target"]


class FilteredPosting(BaseModel):
    """A fetched posting left out of the analysis, and why, so the gap between postings
    fetched and postings analysed can be shown posting by posting."""

    posting: Posting = Field(description="The posting as fetched.")
    reason: FilterReason = Field(description="Which check left it out.")
    detail: str = Field(default="", description="One line on why, for the reader.")


# --- Step 4: analyse --------------------------------------------------------------------


class PostingAnalysis(BaseModel):
    """What the LLM read from one posting."""

    posting_id: str = Field(description="The id of the posting analysed.")
    skills: list[str] = Field(
        default_factory=list, description="Skills the posting asks for, as written in it."
    )
    relevant: bool = Field(description="True if the posting is really for the requested role.")


class BatchAnalysis(BaseModel):
    """The LLM's skill extraction for one batch of postings."""

    results: list[PostingAnalysis] = Field(
        default_factory=list, description="One entry per posting id in the batch."
    )


class EmployerCount(BaseModel):
    """How many relevant postings one employer has."""

    name: str = Field(description="Employer name.")
    count: int = Field(ge=0, description="Number of relevant postings from this employer.")
    posting_ids: list[str] = Field(default_factory=list, description="Postings behind the count.")


class SkillCount(BaseModel):
    """How often one skill is asked for, counted once per posting."""

    skill: str = Field(description="Canonical skill name after merging spelling variants.")
    count: int = Field(ge=0, description="Number of relevant postings asking for this skill.")
    share: float = Field(ge=0, le=1, description="count divided by relevant postings.")
    posting_ids: list[str] = Field(default_factory=list, description="Postings behind the count.")


class SalaryStats(BaseModel):
    """Pay from disclosed, non-predicted salaries, in one currency and period."""

    currency: str = Field(pattern=_CURRENCY, description="Three-letter currency code.")
    period: PayPeriod = Field(description="Pay period all figures are converted to.")
    median: float = Field(ge=0, description="Median salary.")
    p25: float = Field(ge=0, description="25th percentile salary.")
    p75: float = Field(ge=0, description="75th percentile salary.")
    disclosed_count: int = Field(
        ge=0, description="Postings that state a salary that is not Adzuna's prediction."
    )
    disclosure_share: float = Field(
        ge=0, le=1, description="Share of relevant postings that disclose a non-predicted salary."
    )
    outliers_removed: int = Field(default=0, ge=0, description="Salaries dropped as outliers.")
    excluded_predicted: int = Field(
        default=0, ge=0, description="Salaries left out because Adzuna estimated them."
    )
    excluded_unusable: int = Field(
        default=0, ge=0, description="Disclosed salaries left out because no pay period fits."
    )
    source_currency: str = Field(
        default="", description="Currency the postings quoted pay in, before conversion."
    )
    fx_rate: float = Field(
        default=1.0, gt=0, description="Units of currency per unit of source_currency."
    )
    fx_rates_as_of: str = Field(default="", description="Date of the fixed exchange-rate table.")
    posting_ids: list[str] = Field(
        default_factory=list, description="Postings whose salaries make up the figures."
    )

    @model_validator(mode="after")
    def _percentiles_in_order(self) -> SalaryStats:
        if not self.p25 <= self.median <= self.p75:
            raise ValueError("salary percentiles must satisfy p25 <= median <= p75")
        return self


class MarketStats(BaseModel):
    """Numbers computed in Python from the postings; the LLM never produces these."""

    relevant_postings: int = Field(ge=0, description="Number of relevant postings analysed.")
    posting_ids: list[str] = Field(
        default_factory=list, description="Ids of every relevant posting."
    )
    share_last_7_days: float = Field(ge=0, le=1, description="Share posted in the last 7 days.")
    share_last_14_days: float = Field(ge=0, le=1, description="Share posted in the last 14 days.")
    share_last_30_days: float = Field(ge=0, le=1, description="Share posted in the last 30 days.")
    share_older_than_30_days: float = Field(
        default=0, ge=0, le=1, description="Share posted more than 30 days ago."
    )
    share_stale: float = Field(
        default=0,
        ge=0,
        le=1,
        description="Share posted more than STALE_DAYS (21) days ago: roles staying open.",
    )
    remote_posting_ids: list[str] = Field(
        default_factory=list,
        description="Ids of postings whose title or snippet mentions remote or home working.",
    )
    remote_share: float = Field(
        default=0, ge=0, le=1, description="Share of relevant postings that mention remote work."
    )
    distinct_employers: int = Field(ge=0, description="Number of different employers.")
    top_employers: list[EmployerCount] = Field(
        default_factory=list, description="Top employers by posting count."
    )
    salary: SalaryStats | None = Field(
        default=None, description="Pay figures; null when no usable salaries were found."
    )
    skills: list[SkillCount] = Field(
        default_factory=list, description="Skills ranked by share of postings."
    )


# --- Step 5: the brief -------------------------------------------------------------------


class SalaryBand(BaseModel):
    """A recommended pay range, always with its currency and period."""

    currency: str = Field(pattern=_CURRENCY, description="Three-letter currency code, e.g. 'INR'.")
    period: PayPeriod = Field(description="Pay period of the band, e.g. annual.")
    low: float = Field(ge=0, description="Bottom of the band.")
    high: float = Field(ge=0, description="Top of the band.")

    @model_validator(mode="after")
    def _low_not_above_high(self) -> SalaryBand:
        if self.low > self.high:
            raise ValueError("salary band low must not be above high")
        return self


class Insight(BaseModel):
    """One finding, with how much evidence is behind it."""

    dimension: Dimension = Field(description="Which part of the market the finding is about.")
    finding: str = Field(min_length=1, description="One sentence that includes its number.")
    confidence: Confidence = Field(description="High, Medium or Low, set by the rules in code.")
    evidence_count: int = Field(ge=0, description="Number of postings behind this finding.")
    posting_ids: list[str] = Field(
        default_factory=list, description="Ids of the postings behind this finding."
    )


class Recommendations(BaseModel):
    """What to put in the job ad."""

    job_title: str = Field(min_length=1, description="Suggested job title for the ad.")
    salary_band: SalaryBand | None = Field(
        default=None, description="Suggested pay range; null when no salaries were disclosed."
    )
    lead_skills: list[str] = Field(
        default_factory=list,
        max_length=6,
        description="3-6 skills to lead the job description with; fewer if evidence is thin.",
    )


class HiringOutlook(BaseModel):
    """Exactly one outlook label per brief, with a one-line reason."""

    label: OutlookLabel = Field(description="Favourable, Competitive or Hard to fill.")
    reason: str = Field(min_length=1, description="One line explaining the signals behind it.")

    @field_validator("reason")
    @classmethod
    def _one_line(cls, value: str) -> str:
        if "\n" in value.strip():
            raise ValueError("the outlook reason must be one line")
        return value.strip()


class RunNotes(BaseModel):
    """How the brief was made: questions, counts, retries, assumptions and errors."""

    questions_and_answers: list[QA] = Field(
        default_factory=list, description="Every question asked and the answer given."
    )
    postings_fetched: int = Field(ge=0, description="Postings fetched before filtering.")
    postings_analysed: int = Field(ge=0, description="Relevant postings analysed.")
    retries_used: int = Field(ge=0, le=2, description="Broadening retries used, from 0 to 2.")
    assumptions: list[str] = Field(
        default_factory=list, description="Every default the agent chose."
    )
    errors: list[str] = Field(
        default_factory=list, description="API or LLM failures met during the run."
    )


class DraftFinding(BaseModel):
    """The LLM's wording for one insight the code prepared."""

    key: str = Field(description="The insight key exactly as given, e.g. 'demand_volume'.")
    finding: str = Field(min_length=1, description="One sentence, numbers copied from its facts.")


class BriefDraft(BaseModel):
    """The words of the brief, written by the LLM. Labels, confidence tags, evidence
    counts, posting ids and the salary band are set by code, so they are not here."""

    summary: str = Field(description="2-3 sentences on the market for this role and location.")
    findings: list[DraftFinding] = Field(
        default_factory=list, description="One sentence for each insight key given."
    )
    job_title: str = Field(min_length=1, description="Suggested job title for the ad.")
    lead_skills: list[str] = Field(
        default_factory=list,
        max_length=6,
        description="3-6 skills from the skill list given, most requested first.",
    )
    outlook_reason: str = Field(
        min_length=1, description="One line explaining the outlook label from its signals."
    )

    @field_validator("summary")
    @classmethod
    def _two_or_three_sentences(cls, value: str) -> str:
        sentences = count_sentences(value)
        if not 2 <= sentences <= 3:
            raise ValueError(f"summary must be 2-3 sentences, got {sentences}")
        return value.strip()

    @field_validator("outlook_reason")
    @classmethod
    def _one_line(cls, value: str) -> str:
        if "\n" in value.strip():
            raise ValueError("the outlook reason must be one line")
        return value.strip()


class MarketBrief(BaseModel):
    """The final output, rendered as both JSON and Markdown."""

    role: str = Field(description="The role the brief is about.")
    location: str = Field(description="The location the brief is about.")
    generated_at: datetime = Field(description="When the brief was generated.")
    summary: str = Field(description="2-3 sentences on the market for this role and location.")
    insights: list[Insight] = Field(
        default_factory=list, description="Findings, each with confidence and evidence count."
    )
    recommendations: Recommendations = Field(description="Job title, salary band and top skills.")
    hiring_outlook: HiringOutlook = Field(description="Exactly one outlook label with a reason.")
    run_notes: RunNotes = Field(description="Questions, counts, retries and assumptions.")

    @field_validator("summary")
    @classmethod
    def _two_or_three_sentences(cls, value: str) -> str:
        sentences = count_sentences(value)
        if not 2 <= sentences <= 3:
            raise ValueError(f"summary must be 2-3 sentences, got {sentences}")
        return value.strip()
