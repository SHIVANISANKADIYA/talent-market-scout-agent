"""Offline smoke test for the full graph.

Fakes only the LLM calls (canned responses, no network to any AI provider needed);
the Adzuna tool call is REAL. This validates graph wiring, state reducers, the
interrupt()/Command(resume=...) pause-and-resume flow, and ToolNode execution --
everything except actual LLM output quality -- which is exactly what's testable
while LLM provider domains are network-blocked but Adzuna is not.

Run with: .venv/bin/python -m tests.test_graph_smoke
"""

import uuid

from langchain_core.messages import AIMessage
from langgraph.types import Command

import src.nodes.analyze_market as analyze_mod
import src.nodes.clarify as clarify_mod
import src.nodes.fetch_postings as fetch_mod
import src.nodes.intake as intake_mod
import src.nodes.plan_search as plan_search_mod
import src.nodes.write_brief as write_mod
from src.graph import build_graph
from src.main import _initial_state
from src.nodes.analyze_market import _SkillBatchResult, _SkillTally
from src.state import (
    HiringOutlook,
    Insight,
    IntakeResult,
    MarketBrief,
    Recommendations,
    RunNotes,
    SearchPlan,
)


class _FakeModel:
    """Stands in for ChatGoogleGenerativeAI: same .invoke/.bind_tools/.with_structured_output
    surface, but returns pre-scripted responses from a shared queue instead of calling out.
    """

    def __init__(self, queue: list):
        self._queue = queue

    def with_structured_output(self, schema):
        return self

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        if not self._queue:
            raise AssertionError("Fake model ran out of scripted responses")
        return self._queue.pop(0)


def _patch(module, queue: list):
    module.get_model = lambda: _FakeModel(queue)


def _fake_search_plan(country_code: str, where: str) -> SearchPlan:
    # Small target_count/viable_floor so one fetch page is "enough" -- keeps this
    # smoke test to a single tool call instead of exercising the broaden loop too.
    return SearchPlan(
        title_variants=["Data Analyst"],
        country_code=country_code,
        where=where,
        date_range_days=30,
        target_count=10,
        viable_floor=5,
    )


def _fake_tool_call_message(title: str, country_code: str, where: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "search_jobs",
                "args": {"title": title, "country_code": country_code, "where": where, "results_per_page": 20},
                "id": "call_1",
                "type": "tool_call",
            }
        ],
    )


_STOP_CALLING_TOOLS = AIMessage(content="I have enough coverage.", tool_calls=[])


def _fake_brief() -> MarketBrief:
    # Only summary/insights/recommendations/hiring_outlook.reason actually get kept
    # from this -- write_brief_node overwrites demand_stats/compensation_stats/
    # skills/run_notes/role/location/hiring_outlook.verdict/insight confidences with
    # the real, deterministically-computed values afterwards.
    return MarketBrief(
        role="placeholder",
        location="placeholder",
        summary="Placeholder summary.",
        insights=[Insight(statement="Placeholder insight.", confidence="Low", postings_backing=1, basis="placeholder")],
        recommendations=Recommendations(
            suggested_job_title="Data Analyst", salary_band_currency="INR", top_skills_to_lead_jd=["SQL"]
        ),
        hiring_outlook=HiringOutlook(verdict="Competitive", reason="placeholder"),
        demand_stats=analyze_mod.DemandStats(
            total_postings_analyzed=0, duplicates_removed=0, date_range_days=30,
            postings_per_week=0.0, distinct_employers=0, top_employers=[], employer_concentration_pct=0.0,
        ),
        compensation_stats=analyze_mod.CompensationStats(
            currency="INR", postings_with_salary=0, postings_without_salary=0,
            salary_disclosure_rate_pct=0.0, postings_hourly_detected=0,
            postings_annualized_from_hourly=0, predicted_salary_share_pct=0.0,
        ),
        skills=[],
        run_notes=RunNotes(postings_analyzed=0, broaden_attempts=0),
    )


def run_clear_path_scenario():
    _patch(intake_mod, [IntakeResult(role="Data Analyst", location="Bangalore", is_clear=True)])
    _patch(plan_search_mod, [_fake_search_plan("in", "Bangalore")])
    _patch(
        fetch_mod,
        [_fake_tool_call_message("Data Analyst", "in", "Bangalore"), _STOP_CALLING_TOOLS],
    )
    _patch(analyze_mod, [_SkillBatchResult(skills=[_SkillTally(skill="SQL", postings_mentioning=3)])])
    _patch(write_mod, [_fake_brief()])

    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    result = graph.invoke(_initial_state("Data Analyst, Bangalore"), config=config)

    assert "__interrupt__" not in result, "clear request should not pause"
    brief: MarketBrief = result["brief"]
    assert brief.role == "Data Analyst"
    assert brief.demand_stats.total_postings_analyzed > 0, "expected real Adzuna postings"
    print(f"PASS: clear path end-to-end ({brief.demand_stats.total_postings_analyzed} real postings analyzed)")


def run_ambiguous_path_scenario():
    _patch(
        intake_mod,
        [
            IntakeResult(
                role="Engineer",
                location="Texas",
                is_clear=False,
                clarifying_questions=["Which engineering discipline?", "Which city in Texas?"],
            )
        ],
    )
    _patch(clarify_mod, [IntakeResult(role="Software Engineer", location="Austin", is_clear=True)])
    _patch(plan_search_mod, [_fake_search_plan("us", "Austin")])
    _patch(
        fetch_mod,
        [_fake_tool_call_message("Software Engineer", "us", "Austin"), _STOP_CALLING_TOOLS],
    )
    _patch(analyze_mod, [_SkillBatchResult(skills=[_SkillTally(skill="Python", postings_mentioning=4)])])
    _patch(write_mod, [_fake_brief()])

    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    result = graph.invoke(_initial_state("Engineer, Texas"), config=config)

    assert "__interrupt__" in result, "ambiguous request should pause for clarification"
    pending = result["__interrupt__"][0]
    questions = pending.value["questions"]
    assert len(questions) == 2

    result = graph.invoke(Command(resume={"q1": "Software Engineer", "q2": "Austin"}), config=config)
    assert "__interrupt__" not in result, "should not pause a second time"
    brief: MarketBrief = result["brief"]
    assert brief.role == "Software Engineer"
    assert brief.demand_stats.total_postings_analyzed > 0, "expected real Adzuna postings"
    print(f"PASS: ambiguous path pause+resume end-to-end ({brief.demand_stats.total_postings_analyzed} real postings analyzed)")


if __name__ == "__main__":
    run_clear_path_scenario()
    run_ambiguous_path_scenario()
    print("\nAll smoke tests passed.")
