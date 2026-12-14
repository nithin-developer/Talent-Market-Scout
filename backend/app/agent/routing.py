"""Conditional routing functions for the LangGraph workflow."""

from __future__ import annotations

from typing import Literal

from app.agent.state import AgentState
from app.config import get_settings


def route_clarity(state: AgentState) -> Literal["plan_search", "clarify_request"]:
    """Route to search planning when request is clear, otherwise pause for clarification."""
    if state.get("is_clear", False):
        return "plan_search"
    return "clarify_request"


def route_sufficiency(
    state: AgentState,
) -> Literal["analyze_market", "broaden_search", "fail_run"]:
    """Decide whether to analyze collected postings, broaden search, or fail safely."""
    if state.get("is_sufficient", False):
        return "analyze_market"

    cfg = get_settings()
    if state.get("search_attempt", 0) < cfg.max_search_retries:
        return "broaden_search"

    has_api_error = any(str(e).startswith("Jobs API error:") for e in state.get("errors", []))
    if len(state.get("jobs", [])) == 0 and has_api_error:
        return "fail_run"

    return "analyze_market"
