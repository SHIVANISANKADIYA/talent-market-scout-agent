"""CLI driver: invoke the graph, handle the clarification pause, save output."""

import sys
import uuid
from pathlib import Path

from langgraph.types import Command

from src.graph import build_graph
from src.render import brief_to_markdown
from src.state import MarketBrief


def _initial_state(raw_request: str) -> dict:
    return {
        "raw_request": raw_request,
        "role": None,
        "location": None,
        "requested_location": None,
        "seniority": None,
        "remote_or_onsite": None,
        "currency": None,
        "is_clear": False,
        "clarifying_questions": [],
        "clarifying_answers": {},
        "clarification_history": [],
        "broaden_attempts": 0,
        "search_plan": None,
        "fetch_messages": [],
        "tool_call_count": 0,
        "postings": [],
        "duplicates_removed": 0,
        "demand_stats": None,
        "compensation_stats": None,
        "skill_counts": [],
        "run_notes": [],
        "errors": [],
        "brief": None,
    }


def run(raw_request: str, out_dir: Path | None = None) -> MarketBrief:
    graph = build_graph()
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    result = graph.invoke(_initial_state(raw_request), config=config)

    qa_log: list[tuple[str, str]] = []
    while "__interrupt__" in result:
        pending = result["__interrupt__"][0]
        questions = pending.value["questions"]
        answers = {}
        for i, question in enumerate(questions):
            print(f"Q{i + 1}: {question}")
            answer = input("> ")
            answers[f"q{i + 1}"] = answer
            qa_log.append((question, answer))
        result = graph.invoke(Command(resume=answers), config=config)

    brief: MarketBrief = result["brief"]
    brief_json = brief.model_dump_json(indent=2)
    print(brief_json)

    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "request.txt").write_text(raw_request + "\n")
        (out_dir / "brief.json").write_text(brief_json + "\n")
        (out_dir / "brief.md").write_text(brief_to_markdown(brief))
        if qa_log:
            qa_md = "\n".join(f"**Q:** {q}\n\n**A:** {a}\n" for q, a in qa_log)
            (out_dir / "qa.md").write_text(qa_md)

    return brief


def main() -> None:
    if len(sys.argv) < 2:
        print('Usage: python -m src.main "<role>, <location>" [output_dir]')
        sys.exit(1)
    raw_request = sys.argv[1]
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    run(raw_request, out_dir)


if __name__ == "__main__":
    main()
