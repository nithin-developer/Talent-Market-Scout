"""Phase 8 tests: search sufficiency evaluation, max-2-retry broadening, and failure routing."""

from typing import Any

import pytest
from langgraph.graph import END, START, StateGraph

from app.agent.nodes import broaden_search, evaluate_postings, fail_run
from app.agent.routing import route_sufficiency
from app.agent.state import AgentState, create_initial_state
from app.config import Settings


def _make_jobs(n: int) -> list[dict[str, Any]]:
    return [{"id": str(i), "title": "Role", "url": f"https://example.com/{i}"} for i in range(n)]


def test_sufficient_postings_routes_directly_to_analyze(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    monkeypatch.setattr("app.config.Settings.model_config", {**Settings.model_config, "env_file": None})

    state = create_initial_state({"role": "Data Analyst", "location": "Bangalore"})
    state["jobs"] = _make_jobs(30)
    update = evaluate_postings(state)
    state.update(update)

    assert state["is_sufficient"] is True
    assert state["limited_evidence"] is False
    assert route_sufficiency(state) == "analyze_market"


def test_insufficient_postings_broadens_at_most_twice(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    monkeypatch.setattr("app.config.Settings.model_config", {**Settings.model_config, "env_file": None})

    search_calls = 0

    def _fake_search(state: AgentState) -> dict[str, Any]:
        nonlocal search_calls
        search_calls += 1
        # Always return fewer than 30 postings (12) to force retries
        return {"jobs": _make_jobs(12)}

    def _analyze_stub(state: AgentState) -> dict[str, Any]:
        return {"status": "completed"}

    builder = StateGraph(AgentState)
    builder.add_node("search", _fake_search)
    builder.add_node("evaluate_postings", evaluate_postings)
    builder.add_node("broaden_search", broaden_search)
    builder.add_node("analyze_market", _analyze_stub)
    builder.add_node("fail_run", fail_run)

    builder.add_edge(START, "search")
    builder.add_edge("search", "evaluate_postings")
    builder.add_conditional_edges(
        "evaluate_postings",
        route_sufficiency,
        {
            "analyze_market": "analyze_market",
            "broaden_search": "broaden_search",
            "fail_run": "fail_run",
        },
    )
    builder.add_edge("broaden_search", "search")
    builder.add_edge("analyze_market", END)
    builder.add_edge("fail_run", END)

    graph = builder.compile()
    init = create_initial_state({"role": "Senior Niche Analyst", "location": "Austin, TX"})
    init["search_plan"] = {
        "primary_query": "Senior Niche Analyst",
        "title_variants": [],
        "location": "Austin, TX",
        "country": "us",
        "max_days_old": 30,
    }
    res = graph.invoke(init)

    # 1 initial + 2 retries = 3 total searches, then proceeds with limited_evidence=True
    assert search_calls == 3
    assert res["search_attempt"] == 2
    assert res["limited_evidence"] is True
    assert res["status"] == "completed"
    assert res["search_plan"]["primary_query"] == "Niche Analyst"
    assert res["search_plan"]["location"] == "TX"
    assert res["search_plan"]["max_days_old"] == 90


def test_zero_postings_with_api_errors_routes_to_fail_run(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    monkeypatch.setattr("app.config.Settings.model_config", {**Settings.model_config, "env_file": None})

    state = create_initial_state({"role": "Data Analyst", "location": "Bangalore"})
    state["jobs"] = []
    state["search_attempt"] = 2
    state["errors"] = ["Jobs API error: Adzuna rate limit exceeded (429)."]
    state.update(evaluate_postings(state))

    assert route_sufficiency(state) == "fail_run"
    failed = fail_run(state)
    assert failed["status"] == "failed"


def test_zero_postings_without_api_errors_continues_with_limited_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    monkeypatch.setattr("app.config.Settings.model_config", {**Settings.model_config, "env_file": None})

    state = create_initial_state({"role": "Underwater Basket Weaver", "location": "Smallville"})
    state["jobs"] = []
    state["search_attempt"] = 2
    state["errors"] = []
    state.update(evaluate_postings(state))

    assert state["limited_evidence"] is True
    assert route_sufficiency(state) == "analyze_market"
