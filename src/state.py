"""Graph state and structured-output schemas for the Talent Market Scout Agent.

Every AgentState field is one of exactly four things: parsed user intent,
a routing-decision input, raw evidence, or a derived/output artifact. That
mapping is what makes the graph explainable field-by-field in the interview.
"""

from datetime import date, datetime
from typing import Annotated, Literal, TypedDict

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Structured LLM outputs
# ---------------------------------------------------------------------------


class IntakeResult(BaseModel):
    """Structured output of intake_node: parsed request + clarity verdict."""

    role: str | None = None
    location: str | None = None
    seniority: str | None = None
    remote_or_onsite: Literal["remote", "onsite", "hybrid"] | None = None
    currency: str | None = Field(None, description="ISO 4217 code if the user named one")
    is_clear: bool
    clarifying_questions: list[str] = Field(default_factory=list, max_length=3)


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(description="2-4 role title synonyms to search")
    country_code: str = Field(description="One of Adzuna's supported 2-letter country codes")
    where: str = Field(description="Free-text place name passed to Adzuna's `where` param")
    seniority: str | None = None
    remote_preference: str | None = None
    date_range_days: int
    target_count: int
    viable_floor: int = Field(description="target_count // 2; below this, broaden the search")


class Posting(BaseModel):
    id: str
    title: str
    company: str | None = None
    location_display: str | None = None
    created: datetime | None = None
    salary_min: float | None = None
    salary_max: float | None = None
    salary_is_predicted: bool = False
    contract_time: str | None = None
    contract_type: str | None = None
    category_label: str | None = None
    redirect_url: str | None = None
    description_snippet: str | None = None
    source_query: str = Field(description="Which title variant produced this posting")


class EmployerCount(BaseModel):
    name: str
    count: int


class DemandStats(BaseModel):
    total_postings_analyzed: int
    duplicates_removed: int
    date_range_days: int
    newest_posting_date: date | None = None
    oldest_posting_date: date | None = None
    postings_per_week: float
    distinct_employers: int
    top_employers: list[EmployerCount]
    employer_concentration_pct: float = Field(
        description="Top employer's share of total postings, 0-100"
    )


class CompensationStats(BaseModel):
    currency: str = Field(description="Native currency of the country searched")
    requested_currency: str | None = Field(
        None, description="User's requested display currency, if different; not converted"
    )
    postings_with_salary: int
    postings_without_salary: int
    salary_disclosure_rate_pct: float
    postings_hourly_detected: int
    postings_annualized_from_hourly: int
    median_annual_salary: float | None = None
    p25_annual_salary: float | None = None
    p75_annual_salary: float | None = None
    min_annual_salary: float | None = None
    max_annual_salary: float | None = None
    predicted_salary_share_pct: float = Field(
        description="% of salaried postings Adzuna itself flagged as ML-predicted, not disclosed"
    )


class SkillCount(BaseModel):
    skill: str
    postings_mentioning: int
    pct_of_analyzed: float


class Insight(BaseModel):
    statement: str
    confidence: Literal["High", "Medium", "Low"]
    postings_backing: int
    basis: str = Field(description="Short pointer to which stat/field backs this insight")


class Recommendations(BaseModel):
    suggested_job_title: str
    salary_band_min: float | None = None
    salary_band_max: float | None = None
    salary_band_currency: str
    top_skills_to_lead_jd: list[str]


class HiringOutlook(BaseModel):
    verdict: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str


class RunNotes(BaseModel):
    questions_asked: list[str] = Field(default_factory=list)
    answers_given: dict[str, str] = Field(default_factory=dict)
    postings_analyzed: int
    broaden_attempts: int
    assumptions: list[str] = Field(default_factory=list)
    errors_encountered: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    role: str
    location: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    demand_stats: DemandStats
    compensation_stats: CompensationStats
    skills: list[SkillCount]
    run_notes: RunNotes


# ---------------------------------------------------------------------------
# Graph state
# ---------------------------------------------------------------------------


def _append(left: list, right: list) -> list:
    return left + right


class AgentState(TypedDict):
    # Parsed user intent
    raw_request: str
    role: str | None
    location: str | None
    requested_location: str | None
    seniority: str | None
    remote_or_onsite: str | None
    currency: str | None

    # Routing-decision inputs
    is_clear: bool
    clarifying_questions: list[str]
    clarifying_answers: dict[str, str]
    clarification_history: Annotated[list, _append]
    broaden_attempts: int

    # Working evidence
    search_plan: SearchPlan | None
    fetch_messages: Annotated[list, _append]
    tool_call_count: int
    postings: list[Posting]
    duplicates_removed: int

    # Derived/output artifacts
    demand_stats: DemandStats | None
    compensation_stats: CompensationStats | None
    skill_counts: list[SkillCount]
    run_notes: Annotated[list[str], _append]
    errors: Annotated[list[str], _append]
    brief: MarketBrief | None
