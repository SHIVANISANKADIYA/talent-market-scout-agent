
"""FastAPI interface for the Talent Market Scout Agent."""

import uuid

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from langgraph.types import Command
from pathlib import Path
from fastapi.responses import FileResponse

from src.graph import build_graph
from src.render import brief_to_markdown


app = FastAPI(
    title="Talent Market Scout Agent",
    description="AI-powered talent market analysis using LangGraph and Adzuna.",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "https://shivanisankadiya.github.io",
        "http://localhost:5500",
        "http://127.0.0.1:5500",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)
@app.get("/", include_in_schema=False)
def home():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


# Compile the graph once when the API starts.
graph = build_graph()


class AnalyzeRequest(BaseModel):
    raw_request: str = Field(
        min_length=3,
        description="Example: Software Engineer, Fort Worth, Texas",
    )


class ClarifyRequest(BaseModel):
    session_id: str
    answers: dict[str, str]


def initial_state(raw_request: str) -> dict:
    """Create the initial state expected by AgentState."""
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


def format_result(result: dict, session_id: str) -> dict:
    """Return either clarification questions or the completed report."""

    if "__interrupt__" in result:
        pending = result["__interrupt__"][0]
        return {
            "status": "needs_clarification",
            "session_id": session_id,
            "questions": pending.value["questions"],
        }

    brief = result["brief"]

    return {
        "status": "completed",
        "session_id": session_id,
        "brief": brief.model_dump(mode="json"),
        "postings": [posting.model_dump(mode="json") for posting in result.get("postings", [])],
        "duplicates_removed": result.get("duplicates_removed", 0),
        "markdown": brief_to_markdown(brief),
    }


@app.get("/health")
def health():
    return {"status": "ok", "message": "Talent Market Scout API is running."}


@app.post("/api/analyze")
def analyze(request: AnalyzeRequest):
    """Start a new market analysis."""

    session_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": session_id}}

    try:
        result = graph.invoke(
            initial_state(request.raw_request),
            config=config,
        )
        return format_result(result, session_id)

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Analysis failed. Please try again.",
        )


@app.post("/api/clarify")
def clarify(request: ClarifyRequest):
    """Resume an interrupted analysis using the user's answers."""

    config = {"configurable": {"thread_id": request.session_id}}

    try:
        result = graph.invoke(
            Command(resume=request.answers),
            config=config,
        )
        return format_result(result, request.session_id)

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Could not resume this analysis. Please start a new request.",
        )
