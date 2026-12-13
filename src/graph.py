"""Builds and compiles the Talent Market Scout Agent's StateGraph."""

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

from src.nodes.analyze_market import analyze_market_node
from src.nodes.broaden_search import broaden_search_node
from src.nodes.clarify import clarify_node, merge_answers_node
from src.nodes.fetch_postings import (
    dedup_postings_node,
    fetch_llm_node,
    route_enough_postings,
    route_fetch_tools,
)
from src.nodes.intake import intake_node, route_is_clear
from src.nodes.plan_search import plan_search_node
from src.nodes.write_brief import write_brief_node
from src.state import AgentState
from src.tools.adzuna_tool import search_jobs


def build_graph():
    builder = StateGraph(AgentState)

    builder.add_node("intake", intake_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("merge_answers", merge_answers_node)
    builder.add_node("plan_search", plan_search_node)
    builder.add_node("fetch_llm", fetch_llm_node)
    builder.add_node("tool_node", ToolNode([search_jobs], messages_key="fetch_messages"))
    builder.add_node("dedup_postings", dedup_postings_node)
    builder.add_node("broaden_search", broaden_search_node)
    builder.add_node("analyze_market", analyze_market_node)
    builder.add_node("write_brief", write_brief_node)

    builder.set_entry_point("intake")

    builder.add_conditional_edges(
        "intake", route_is_clear, {"clarify": "clarify", "plan_search": "plan_search"}
    )
    builder.add_edge("clarify", "merge_answers")
    builder.add_conditional_edges(
    "merge_answers",
    route_is_clear,
    {
        "clarify": "clarify",
        "plan_search": "plan_search",
    },
 )
    builder.add_edge("plan_search", "fetch_llm")

    builder.add_conditional_edges(
        "fetch_llm", route_fetch_tools, {"tool_node": "tool_node", "dedup_postings": "dedup_postings"}
    )
    builder.add_edge("tool_node", "fetch_llm")

    builder.add_conditional_edges(
        "dedup_postings",
        route_enough_postings,
        {"broaden_search": "broaden_search", "analyze_market": "analyze_market"},
    )
    builder.add_edge("broaden_search", "fetch_llm")
    builder.add_edge("analyze_market", "write_brief")
    builder.add_edge("write_brief", END)

    return builder.compile(checkpointer=InMemorySaver())
