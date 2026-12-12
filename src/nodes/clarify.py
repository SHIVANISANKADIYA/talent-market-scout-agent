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
    return {"clarifying_answers": answers}


MERGE_SYSTEM_PROMPT = """You are folding a user's answers to clarifying questions into \
an already-parsed hiring request. Given the original role/location/seniority/remote \
preference/currency (any may be missing) and the questions+answers, produce the best \
possible updated values for role and location (and seniority/remote_or_onsite/currency \
if the answers mention them). Do not ask further questions -- if an answer is still \
vague, make the best reasonable interpretation and note the residual ambiguity instead \
of leaving a field empty."""


def merge_answers_node(state: AgentState) -> dict:
    qa_lines = "\n".join(
        f"Q: {q}\nA: {state['clarifying_answers'].get(f'q{i + 1}', '')}"
        for i, q in enumerate(state["clarifying_questions"])
    )
    context = (
        f"role={state['role']!r} location={state['location']!r} "
        f"seniority={state['seniority']!r} remote_or_onsite={state['remote_or_onsite']!r} "
        f"currency={state['currency']!r}\n\n{qa_lines}"
    )

    model = get_model().with_structured_output(IntakeResult)
    result: IntakeResult = model.invoke(
        [
            ("system", MERGE_SYSTEM_PROMPT),
            ("human", context),
        ]
    )

    notes = []
    if not result.role or not result.location:
        notes.append("Clarifying answers still left role/location underspecified; proceeding with best guess.")

    return {
        "role": result.role or state["role"],
        "location": result.location or state["location"],
        "seniority": result.seniority or state["seniority"],
        "remote_or_onsite": result.remote_or_onsite or state["remote_or_onsite"],
        "currency": result.currency or state["currency"],
        "run_notes": notes,
    }
