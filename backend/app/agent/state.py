"""Typed LangGraph state definitions for the Talent Market Scout workflow."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated, Any, Literal, TypedDict
from uuid import uuid4

from langgraph.graph import add_messages


class HiringRequest(TypedDict, total=False):
    role: str
    location: str
    country: str
    seniority: str
    work_mode: str
    currency: str
    employment_type: str


class AgentState(TypedDict, total=False):
    request: HiringRequest
    messages: Annotated[list, add_messages]
    is_clear: bool
    missing_information: list[str]
    clarification_questions: list[str]
    clarification_answers: dict[str, str]
    search_plan: dict[str, Any]
    jobs: list[dict[str, Any]]
    search_attempt: int
    is_sufficient: bool
    limited_evidence: bool
    analysis: dict[str, Any]
    market_brief: dict[str, Any]
    run_id: str
    started_at: str
    completed_at: str
    status: Literal["running", "interrupted", "completed", "failed"]
    run_notes: list[str]
    errors: list[str]


def create_initial_state(
    request: HiringRequest,
    *,
    run_id: str | None = None,
) -> AgentState:
    """Build a cleanly initialized AgentState for a new scout run."""
    return AgentState(
        request=dict(request),
        messages=[],
        is_clear=False,
        missing_information=[],
        clarification_questions=[],
        clarification_answers={},
        search_plan={},
        jobs=[],
        search_attempt=0,
        is_sufficient=False,
        limited_evidence=False,
        analysis={},
        market_brief={},
        run_id=run_id or f"run-{uuid4().hex[:12]}",
        started_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        completed_at="",
        status="running",
        run_notes=[],
        errors=[],
    )
