"""clarify_node pauses the graph; merge_answers_node folds the answers back in.

clarify_node contains ONLY the interrupt() call and nothing else. LangGraph
re-runs an interrupted node from the top when the graph resumes, so any code
placed before interrupt() here would re-execute on every resume -- it must
stay side-effect-free.
"""

from langgraph.types import interrupt
from src.llm import get_model
from src.state import AgentState, IntakeResult
def clarify_node(state: AgentState) -> dict:
    answers = interrupt({"questions": state["clarifying_questions"]})

    history = [
        {
            "question": question,
            "answer": answers.get(f"q{i + 1}", ""),
        }
        for i, question in enumerate(state["clarifying_questions"])
    ]

    return {
        "clarifying_answers": answers,
        "clarification_history": history,
    }
MERGE_SYSTEM_PROMPT = """You update a hiring request using the user's clarification answers.

IMPORTANT LOCATION RULES:
1. The original requested location is a fixed search boundary.
2. Do not silently replace the original state, country, or region with an unrelated location.
3. If the original location is Texas, accept a city within Texas, such as Austin, Dallas,
   Houston, or San Antonio.
4. If the user provides a location outside the original boundary, do not accept it.
   Keep the original location and ask a new clarifying question requesting a valid city
   within the original boundary.
5. Only change the original location if the user explicitly says they want to change
   their search to a different region.
6. Preserve valid role, seniority, remote preference, and currency information.

If the request is now specific and searchable, set is_clear=true and leave
clarifying_questions empty.

If more clarification is needed, set is_clear=false and provide 1-3 targeted questions.
Do not ask about salary expectations."""



def merge_answers_node(state: AgentState) -> dict:
    qa_lines = "\n".join(
        f"Q: {q}\nA: {state['clarifying_answers'].get(f'q{i + 1}', '')}"
        for i, q in enumerate(state["clarifying_questions"])
    )

    requested_location = state.get("requested_location") or state["location"]

    context = (
        f"Original requested location={requested_location!r}\n"
        f"Current location={state['location']!r}\n"
        f"role={state['role']!r} "
        f"seniority={state['seniority']!r} "
        f"remote_or_onsite={state['remote_or_onsite']!r} "
        f"currency={state['currency']!r}\n\n{qa_lines}"
    )

    model = get_model().with_structured_output(IntakeResult)
    result: IntakeResult = model.invoke(
        [
            ("system", MERGE_SYSTEM_PROMPT),
            ("human", context),
        ]
    )

    new_location = result.location or state["location"]
    new_role = result.role or state["role"]

    # Deterministic boundary check for a Texas search.
    # A city outside Texas must not silently replace the requested state.
    texas_cities = {
        "austin", "dallas", "houston", "san antonio",
        "fort worth", "el paso", "arlington", "plano",
        "corpus christi", "lubbock", "irving", "garland",
        "frisco", "mckinney", "amarillo", "brownsville",
        "mcallen", "killeen", "waco", "denton",
    }

    if requested_location and "texas" in requested_location.lower():
        candidate = new_location.lower().strip()
        is_texas_location = (
            "texas" in candidate
            or any(city in candidate for city in texas_cities)
        )

        if not is_texas_location:
            return {
                "role": new_role,
                "location": requested_location,
                "is_clear": False,
                "clarifying_questions": [
                    "That location is outside the original Texas search. Please provide a city in Texas, such as Austin, Dallas, or Houston."
                ],
                "run_notes": [
                    f"Rejected clarified location '{new_location}' because the original search scope was Texas."
                ],
            }

    notes = []
    if not new_role or not new_location:
        notes.append(
            "Clarifying answers still left role/location underspecified; proceeding with best guess."
        )

    return {
        "role": new_role,
        "location": new_location,
        "seniority": result.seniority or state["seniority"],
        "remote_or_onsite": result.remote_or_onsite or state["remote_or_onsite"],
        "currency": result.currency or state["currency"],
        "is_clear": result.is_clear,
        "clarifying_questions": result.clarifying_questions,
        "run_notes": notes,
    }
