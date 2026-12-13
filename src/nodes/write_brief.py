"""write_brief_node: the LLM writes prose; Python decides every classification
(confidence tags, hiring-outlook verdict) so nothing in the final brief's
categorical judgments is left to the model to get numerically wrong.
"""

from src.config import (
    CONFIDENCE_HIGH_MIN,
    CONFIDENCE_MEDIUM_MIN,
    FEW_EMPLOYERS,
    HIGH_CONCENTRATION_PCT,
    LOW_CONCENTRATION_PCT,
    MANY_EMPLOYERS,
)
from src.llm import get_model
from src.state import AgentState, DemandStats, MarketBrief, RunNotes, SearchPlan


def _confidence_for(count: int) -> str:
    if count >= CONFIDENCE_HIGH_MIN:
        return "High"
    if count >= CONFIDENCE_MEDIUM_MIN:
        return "Medium"
    return "Low"


def compute_hiring_outlook(demand: DemandStats, plan: SearchPlan, broaden_attempts: int) -> tuple[str, str]:
    n = demand.total_postings_analyzed
    if n < plan.viable_floor:
        return (
            "Hard to fill",
            f"only {n} postings found vs. a target of {plan.target_count} (viable floor "
            f"{plan.viable_floor}) after {broaden_attempts} broaden attempt(s) -- thin market signal",
        )
    if (
        n >= plan.target_count
        and demand.distinct_employers >= MANY_EMPLOYERS
        and demand.employer_concentration_pct < LOW_CONCENTRATION_PCT
    ):
        return (
            "Competitive",
            f"{n} postings across {demand.distinct_employers} distinct employers (top employer share "
            f"{demand.employer_concentration_pct:.0f}%) -- many simultaneous openings for candidates to choose from",
        )
    if demand.distinct_employers <= FEW_EMPLOYERS or demand.employer_concentration_pct >= HIGH_CONCENTRATION_PCT:
        return (
            "Favourable",
            f"{n} postings concentrated in {demand.distinct_employers} employers (top employer share "
            f"{demand.employer_concentration_pct:.0f}%) -- limited employer competition for candidates",
        )
    return (
        "Competitive",
        f"{n} postings across {demand.distinct_employers} employers -- moderate competition for candidates",
    )



WRITE_BRIEF_SYSTEM_PROMPT = """You write a talent market brief for a client, given
already-computed demand, compensation, and skills statistics for a role and location.

IMPORTANT COMPENSATION RULES:
- Adzuna salary figures may be employer-disclosed or machine-predicted.
- The data provided does not reliably identify whether a salary is hourly, monthly,
  or annual.
- Never describe salary figures as annual, yearly, per-hour, or monthly.
- Never add "/yr", "per year", or similar pay-period labels.
- Refer to them only as "source-reported salary figures" or
  "indicative source-reported salary range".
- Clearly distinguish employer-disclosed salaries from Adzuna-predicted salaries.
- Do not imply that predicted salaries were disclosed by employers.
- If most salary figures are predicted, mention this limitation.
- Do not invent salary numbers or convert currencies.
- Do not include salary figures, salary ranges, compensation amounts, or pay rates in the         summary or recommendations.
- Do not generate or suggest a salary band.
- Compensation statistics are presented separately by the report renderer.
- Never infer an annual or hourly salary from source-reported figures.

Write:
- summary: 2-3 sentences on the market for this role and location.
  If mentioning compensation, use the safe terminology above.
- insights: concrete findings, each citing the postings_backing count it
  is based on (confidence tags will be assigned separately).
- recommendations: a suggested job title, an indicative source-reported
  salary range if data is available, and top skills to lead the job description with.
- hiring_outlook.reason: a one-line, specific restatement of the given reason_facts
  (do not change the given verdict).

Be honest about thin evidence and compensation limitations rather than
overstating confidence. Do not invent numbers; only use the numbers provided."""


def write_brief_node(state: AgentState) -> dict:
    demand = state["demand_stats"]
    compensation = state["compensation_stats"]
    skills = state["skill_counts"]
    plan = state["search_plan"]

    verdict, reason_facts = compute_hiring_outlook(demand, plan, state["broaden_attempts"])

    model = get_model().with_structured_output(MarketBrief)
    context = (
        f"role={state['role']!r} location={state['location']!r}\n"
        f"demand_stats={demand.model_dump_json()}\n"
        f"compensation_stats={compensation.model_dump_json()}\n"
        f"skills(top 15)={[s.model_dump() for s in skills[:15]]}\n"
        f"hiring_outlook_verdict={verdict!r} reason_facts={reason_facts!r}\n"
        f"run_notes_so_far={state['run_notes']}\n"
        f"errors_so_far={state['errors']}"
    )

    brief: MarketBrief = model.invoke(
        [
            ("system", WRITE_BRIEF_SYSTEM_PROMPT),
            ("human", context),
        ]
    )
    # Do not present an unreliable salary recommendation.
        # Generate the summary from verified statistics, not LLM-generated prose.
    brief.summary = (
        f"The {state['role']} market in {state['location']} contains "
        f"{demand.total_postings_analyzed} analyzed job postings across "
        f"{demand.distinct_employers} distinct employers. "
        "The report summarizes hiring demand, employer activity, and "
        "role-relevant skills based on the available job postings."
    )
    brief.recommendations.salary_band_max = None
    # The LLM only supplies prose -- every classification is recomputed here so it's
    # always traceable to the real counts, never left to the model's arithmetic.
    for insight in brief.insights:
        insight.confidence = _confidence_for(insight.postings_backing)
    brief.hiring_outlook.verdict = verdict
    brief.demand_stats = demand
    brief.compensation_stats = compensation
    brief.skills = skills
    brief.role = state["role"] or brief.role
    brief.location = state["location"] or brief.location
    brief.run_notes = RunNotes(
        questions_asked=[
            item["question"] for item in state["clarification_history"]
        ],
        answers_given={
            f"q{i + 1}": item["answer"]
            for i, item in enumerate(state["clarification_history"])
        },
        postings_analyzed=demand.total_postings_analyzed,
        broaden_attempts=state["broaden_attempts"],
        assumptions=[n for n in state["run_notes"] if n],
        errors_encountered=state["errors"],
    )

    return {"brief": brief}
