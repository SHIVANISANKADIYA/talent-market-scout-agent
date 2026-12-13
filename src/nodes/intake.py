"""intake_node: parse the raw hiring request and decide whether it's clear enough."""

from src.config import SUPPORTED_COUNTRIES
from src.llm import get_model
from src.state import AgentState, IntakeResult

SYSTEM_PROMPT = f"""You parse a hiring request into a structured form and judge whether \
it is clear enough to search real job postings for.

Extract: role, location, seniority (junior/mid/senior, if stated), remote_or_onsite \
(remote/onsite/hybrid, if stated), and currency (ISO 4217, only if the user explicitly \
named one).

Mark is_clear=false, and write 1-3 short, targeted clarifying_questions, if ANY of:
- The role's discipline is ambiguous (e.g. "Engineer" could mean software, civil, \
mechanical, ...).
- The location's scope is too broad or ambiguous to search (e.g. a whole state/country \
rather than a city or metro area).
- The location cannot plausibly be mapped to one of these 19 supported countries: \
{sorted(SUPPORTED_COUNTRIES)}. In that case ask the user to confirm or clarify the country.

If the request is already specific and searchable, set is_clear=true and leave \
clarifying_questions empty. Do not ask more than 3 questions, and do not ask about \
anything not listed above (e.g. don't ask about salary expectations)."""


def intake_node(state: AgentState) -> dict:
    model = get_model().with_structured_output(IntakeResult)
    result: IntakeResult = model.invoke(
        [
            ("system", SYSTEM_PROMPT),
            ("human", state["raw_request"]),
        ]
    )
    return {
        "role": result.role,
        "location": result.location,
        "requested_location": result.location,
        "seniority": result.seniority,
        "remote_or_onsite": result.remote_or_onsite,
        "currency": result.currency,
        "is_clear": result.is_clear,
        "clarifying_questions": result.clarifying_questions,
    }


def route_is_clear(state: AgentState) -> str:
    return "plan_search" if state["is_clear"] else "clarify"
