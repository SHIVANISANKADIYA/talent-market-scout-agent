"""The tool-calling fetch loop: fetch_llm_node + route_fetch_tools (ToolNode lives in
graph.py, imported from langgraph.prebuilt), plus dedup_postings_node and the
enough_postings? routing decision.
"""

import hashlib
import json
from datetime import datetime, timezone

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from src.config import MAX_BROADEN_ATTEMPTS, MAX_POSTINGS, MAX_TOOL_CALLS
from src.llm import get_model
from src.state import AgentState, Posting
from src.tools.adzuna_tool import search_jobs

FETCH_SYSTEM_PROMPT = """You fetch real job postings for a search plan using the \
search_jobs tool. Call it once per title variant in the plan (and a second page if the \
first page looks fully used, i.e. results_per_page postings came back). Stop calling the \
tool once you believe you have broad-enough coverage of the role and location, or if \
repeated calls keep failing. You decide which variants to call and in what order."""


def fetch_llm_node(state: AgentState) -> dict:
    model = get_model().bind_tools([search_jobs])
    existing = state["fetch_messages"]
    new_messages: list = []

    if not existing:
        plan = state["search_plan"]
        new_messages = [
            SystemMessage(content=FETCH_SYSTEM_PROMPT),
            HumanMessage(content=f"Search plan:\n{plan.model_dump_json(indent=2)}"),
        ]
        existing = new_messages

    ai_message = model.invoke(existing)
    new_messages = new_messages + [ai_message]

    increment = len(ai_message.tool_calls) if ai_message.tool_calls else 0
    return {
        "fetch_messages": new_messages,
        "tool_call_count": state["tool_call_count"] + increment,
    }


def route_fetch_tools(state: AgentState) -> str:
    messages = state["fetch_messages"]
    last = messages[-1] if messages else None
    has_pending_calls = isinstance(last, AIMessage) and bool(last.tool_calls)
    if has_pending_calls and state["tool_call_count"] <= MAX_TOOL_CALLS:
        return "tool_node"
    return "dedup_postings"


def _parse_posting(raw: dict, source_query: str) -> Posting:
    company = raw.get("company") or {}
    location = raw.get("location") or {}
    category = raw.get("category") or {}

    created_dt = None
    created_raw = raw.get("created")
    if created_raw:
        try:
            created_dt = datetime.fromisoformat(created_raw.replace("Z", "+00:00"))
        except ValueError:
            created_dt = None

    return Posting(
        id=str(raw.get("id", "")),
        title=raw.get("title", ""),
        company=company.get("display_name"),
        location_display=location.get("display_name"),
        created=created_dt,
        salary_min=raw.get("salary_min"),
        salary_max=raw.get("salary_max"),
        salary_is_predicted=str(raw.get("salary_is_predicted", "0")) == "1",
        contract_time=raw.get("contract_time"),
        contract_type=raw.get("contract_type"),
        category_label=category.get("label"),
        redirect_url=raw.get("redirect_url"),
        description_snippet=raw.get("description"),
        source_query=source_query,
    )


def dedup_postings_node(state: AgentState) -> dict:
    tool_call_titles: dict[str, str] = {}
    for msg in state["fetch_messages"]:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for call in msg.tool_calls:
                tool_call_titles[call["id"]] = call["args"].get("title", "unknown")

    errors: list[str] = []
    raw_postings: list[tuple[dict, str]] = []
    for msg in state["fetch_messages"]:
        if not isinstance(msg, ToolMessage):
            continue
        try:
            payload = json.loads(msg.content)
        except (TypeError, json.JSONDecodeError):
            errors.append(f"Could not parse search_jobs response: {str(msg.content)[:200]}")
            continue
        if not payload.get("ok"):
            errors.append(f"search_jobs failed: {payload.get('error_type')} - {payload.get('message')}")
            continue
        source_query = tool_call_titles.get(msg.tool_call_id, "unknown")
        for raw in payload.get("results", []):
            raw_postings.append((raw, source_query))

    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    postings: list[Posting] = []
    duplicates = 0
    for raw, source_query in raw_postings:
        posting = _parse_posting(raw, source_query)
        dedup_hash = hashlib.sha1(
            "|".join(
                [
                    posting.title.lower(),
                    (posting.company or "").lower(),
                    (posting.location_display or "").lower(),
                ]
            ).encode()
        ).hexdigest()
        if posting.id in seen_ids or dedup_hash in seen_hashes:
            duplicates += 1
            continue
        seen_ids.add(posting.id)
        seen_hashes.add(dedup_hash)
        postings.append(posting)

    notes = [f"Fetched {len(raw_postings)} raw postings, removed {duplicates} duplicates, kept {len(postings)}."]

    if len(postings) > MAX_POSTINGS:
        postings.sort(key=lambda p: p.created or datetime.min.replace(tzinfo=timezone.utc), reverse=True)
        notes.append(f"Truncated to the {MAX_POSTINGS} most recent postings (had {len(postings)} before cap).")
        postings = postings[:MAX_POSTINGS]

    return {"postings": postings, "duplicates_removed": duplicates, "run_notes": notes, "errors": errors}


def route_enough_postings(state: AgentState) -> str:
    plan = state["search_plan"]
    if len(state["postings"]) < plan.viable_floor and state["broaden_attempts"] < MAX_BROADEN_ATTEMPTS:
        return "broaden_search"
    return "analyze_market"
