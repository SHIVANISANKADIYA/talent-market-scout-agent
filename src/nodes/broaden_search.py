"""broaden_search_node: deterministic widening of the search when too few postings
come back. Purely rule-based (no LLM) so it's trivial to explain and predict live.
"""

from langchain_core.messages import HumanMessage

from src.config import BROADEN_DATE_RANGE_STEP, MAX_DATE_RANGE_DAYS
from src.state import AgentState


def broaden_search_node(state: AgentState) -> dict:
    plan = state["search_plan"]
    new_date_range = min(plan.date_range_days + BROADEN_DATE_RANGE_STEP, MAX_DATE_RANGE_DAYS)

    new_where = plan.where
    if "," in plan.where:
        # Drop the most specific qualifier (e.g. "Downtown, Austin" -> "Austin").
        new_where = plan.where.split(",", 1)[1].strip()

    widened = plan.model_copy(update={"date_range_days": new_date_range, "where": new_where})

    note = (
        f"Broaden attempt {state['broaden_attempts'] + 1}: widened date_range_days "
        f"{plan.date_range_days} -> {new_date_range}, where {plan.where!r} -> {new_where!r}."
    )

    return {
        "search_plan": widened,
        "broaden_attempts": state["broaden_attempts"] + 1,
        "run_notes": [note],
        "fetch_messages": [
            HumanMessage(
                content=(
                    "Too few postings so far. Updated search plan, try again:\n"
                    f"{widened.model_dump_json(indent=2)}"
                )
            )
        ],
    }
