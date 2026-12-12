"""plan_search_node: turn parsed intent into a concrete Adzuna search plan."""

from src.config import DEFAULT_DATE_RANGE_DAYS, DEFAULT_TARGET_COUNT, SUPPORTED_COUNTRIES
from src.llm import get_model
from src.state import AgentState, SearchPlan

SYSTEM_PROMPT = f"""You turn a role + location into a concrete job-search plan.

Produce:
- title_variants: 2-4 title synonyms/variants a recruiter would also search for \
(e.g. "Software Engineer" -> also "SWE", "Software Developer").
- country_code: resolve the location to exactly one of these Adzuna-supported country \
codes: {sorted(SUPPORTED_COUNTRIES)}.
- where: the free-text place name to search within (city/metro area is best).
- date_range_days: how many days back to search (default 30 unless the request implies \
otherwise).
- target_count: a reasonable number of postings to aim for (default 150).
- viable_floor: target_count // 2.

Pass seniority and remote_preference through unchanged if provided."""


def plan_search_node(state: AgentState) -> dict:
    model = get_model().with_structured_output(SearchPlan)
    context = (
        f"role={state['role']!r} location={state['location']!r} "
        f"seniority={state['seniority']!r} remote_or_onsite={state['remote_or_onsite']!r}\n\n"
        f"Defaults if unsure: date_range_days={DEFAULT_DATE_RANGE_DAYS}, "
        f"target_count={DEFAULT_TARGET_COUNT}."
    )
    plan: SearchPlan = model.invoke(
        [
            ("system", SYSTEM_PROMPT),
            ("human", context),
        ]
    )
    return {"search_plan": plan}
