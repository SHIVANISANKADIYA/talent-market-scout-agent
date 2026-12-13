"""Unit tests for the deterministic, non-LLM logic: dedup and stats computation.

Run with: .venv/bin/python -m tests.test_dedup_and_stats
(No API keys needed -- nothing here calls the LLM or Adzuna.)
"""

import json
from datetime import datetime, timezone

from langchain_core.messages import AIMessage, ToolMessage

from src.nodes.analyze_market import compute_compensation_stats, compute_demand_stats
from src.nodes.fetch_postings import dedup_postings_node
from src.state import Posting


def _posting(id_, title="Data Analyst", company="Acme", location="Bangalore", salary_min=None, salary_max=None, predicted=False, created="2024-01-01T00:00:00Z"):
    return Posting(
        id=id_,
        title=title,
        company=company,
        location_display=location,
        created=datetime.fromisoformat(created.replace("Z", "+00:00")),
        salary_min=salary_min,
        salary_max=salary_max,
        salary_is_predicted=predicted,
        source_query=title,
    )


def test_dedup_removes_exact_id_and_fuzzy_duplicates():
    raw_job = {
        "id": "1",
        "title": "Data Analyst",
        "company": {"display_name": "Acme"},
        "location": {"display_name": "Bangalore"},
        "created": "2024-01-01T00:00:00Z",
        "salary_min": 600000,
        "salary_max": 900000,
        "salary_is_predicted": "0",
    }
    duplicate_job = dict(raw_job, id="2")  # different id, same title/company/location -> fuzzy dup

    ai_msg = AIMessage(content="", tool_calls=[{"id": "call_1", "name": "search_jobs", "args": {"title": "Data Analyst"}}])
    tool_msg = ToolMessage(
        content=json.dumps({"ok": True, "count": 2, "results": [raw_job, duplicate_job]}),
        tool_call_id="call_1",
    )

    state = {"fetch_messages": [ai_msg, tool_msg]}
    result = dedup_postings_node(state)

    assert len(result["postings"]) == 1, "fuzzy duplicate (same title/company/location) should be removed"
    assert result["duplicates_removed"] == 1


def test_dedup_handles_tool_errors_without_crashing():
    ai_msg = AIMessage(content="", tool_calls=[{"id": "call_1", "name": "search_jobs", "args": {"title": "X"}}])
    tool_msg = ToolMessage(
        content=json.dumps({"ok": False, "error_type": "timeout", "message": "boom", "status_code": None}),
        tool_call_id="call_1",
    )
    state = {"fetch_messages": [ai_msg, tool_msg]}
    result = dedup_postings_node(state)

    assert result["postings"] == []
    assert any("search_jobs failed" in e for e in result["errors"])


def test_demand_stats_employer_concentration():
    postings = [_posting(str(i), company="BigCo") for i in range(5)] + [_posting(str(i + 5), company="SmallCo") for i in range(5)]
    stats = compute_demand_stats(postings, date_range_days=30, duplicates_removed=0)

    assert stats.total_postings_analyzed == 10
    assert stats.distinct_employers == 2
    assert stats.employer_concentration_pct == 50.0



def test_compensation_salary_disclosure_and_no_hourly_guessing():
    postings = [
        _posting("1", salary_min=40, salary_max=60, predicted=False),
        _posting("2", salary_min=800000, salary_max=1000000, predicted=True),
        _posting("3", salary_min=None, salary_max=None),
    ]

    stats = compute_compensation_stats(
        postings, currency="INR", requested_currency=None
    )

    # Both disclosed and predicted salaries count as salary-bearing.
    assert stats.postings_with_salary == 2
    assert stats.postings_without_salary == 1

    # Only the non-predicted salary counts as employer-disclosed.
    assert stats.salary_disclosure_rate_pct == 33.3
    assert stats.predicted_salary_share_pct == 50.0

    # Low values must not be automatically multiplied by 2080.
    assert stats.postings_hourly_detected == 0
    assert stats.postings_annualized_from_hourly == 0
    assert stats.min_annual_salary == 50.0

if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS: {t.__name__}")
    print(f"\n{len(tests)} tests passed.")
