"""Phase 7 tests: LLM-directed search_jobs tool calling and ToolNode integration."""

import json
from functools import partial
from typing import Any

import httpx
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from app.agent.nodes import (
    SearchPlan,
    _compact_tool_message,
    collect_and_dedupe,
    plan_search,
    search_agent,
)
from app.agent.state import AgentState, create_initial_state
from app.tools.adzuna_client import AdzunaClient
from app.tools.jobs_search import search_jobs, set_adzuna_client


class _FakePlanLLM:
    def invoke(self, _messages: Any) -> SearchPlan:
        return SearchPlan(primary_query="Data Analyst", location="Bangalore", country="in")


class _FakeToolCallingLLM:
    """Fake LLM that emits one tool_call for search_jobs, then a final AIMessage."""

    def __init__(self) -> None:
        self._calls = 0

    def bind_tools(self, _tools: Any) -> "_FakeToolCallingLLM":
        return self

    def with_structured_output(self, _schema: Any) -> _FakePlanLLM:
        return _FakePlanLLM()

    def invoke(self, _messages: Any) -> Any:
        self._calls += 1
        if self._calls == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_jobs",
                        "args": {
                            "query": "Data Analyst",
                            "location": "Bangalore",
                            "country": "in",
                            "page": 1,
                        },
                        "id": "call_1",
                        "type": "tool_call",
                    }
                ],
            )
        return AIMessage(content="Retrieved 2 postings for Data Analyst in Bangalore.")


def test_search_jobs_tool_normalizes_and_handles_errors() -> None:
    def ok_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "count": 1,
                "results": [
                    {
                        "id": "555",
                        "title": "Data Analyst",
                        "company": {"display_name": "Joveo"},
                        "location": {"display_name": "Bangalore"},
                        "description": "SQL and Python",
                        "redirect_url": "https://adzuna.in/ad/555",
                    }
                ],
            },
        )

    set_adzuna_client(
        AdzunaClient(app_id="id", app_key="key", transport=httpx.MockTransport(ok_handler))
    )
    try:
        raw = search_jobs.invoke({"query": "Data Analyst", "location": "Bangalore", "country": "in"})
        data = json.loads(raw)
        assert data["ok"] is True
        assert data["fetched"] == 1
        assert data["postings"][0]["id"] == "555"
    finally:
        set_adzuna_client(None)

    # Error handling when credentials are missing
    set_adzuna_client(AdzunaClient(app_id="", app_key=""))
    try:
        err_raw = search_jobs.invoke({"query": "Data Analyst", "location": "Bangalore", "country": "in"})
        err_data = json.loads(err_raw)
        assert err_data["ok"] is False
        assert "ADZUNA_APP_ID" in err_data["error"]
    finally:
        set_adzuna_client(None)


def test_search_agent_graph_executes_tool_node_and_deduplicates() -> None:
    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "count": 2,
                "results": [
                    {
                        "id": "10",
                        "title": "Data Analyst",
                        "company": {"display_name": "Alpha"},
                        "location": {"display_name": "Bangalore"},
                        "description": "SQL",
                        "redirect_url": "https://adzuna.in/ad/10",
                    },
                    {
                        "id": "10",  # duplicate id to verify dedupe
                        "title": "Data Analyst",
                        "company": {"display_name": "Alpha"},
                        "location": {"display_name": "Bangalore"},
                        "description": "SQL",
                        "redirect_url": "https://adzuna.in/ad/10",
                    },
                    {
                        "id": "11",
                        "title": "BI Analyst",
                        "company": {"display_name": "Beta"},
                        "location": {"display_name": "Bangalore"},
                        "description": "Power BI",
                        "redirect_url": "https://adzuna.in/ad/11",
                    },
                ],
            },
        )

    set_adzuna_client(
        AdzunaClient(app_id="id", app_key="key", transport=httpx.MockTransport(handler))
    )
    try:
        fake_llm = _FakeToolCallingLLM()
        builder = StateGraph(AgentState)
        builder.add_node("plan_search", partial(plan_search, llm=fake_llm))
        builder.add_node("search_agent", partial(search_agent, llm=fake_llm))
        builder.add_node("tools", ToolNode([search_jobs]))
        builder.add_node("collect_and_dedupe", collect_and_dedupe)

        builder.add_edge(START, "plan_search")
        builder.add_edge("plan_search", "search_agent")
        builder.add_conditional_edges(
            "search_agent",
            tools_condition,
            {"tools": "tools", "__end__": "collect_and_dedupe"},
        )
        builder.add_edge("tools", "search_agent")
        builder.add_edge("collect_and_dedupe", END)

        graph = builder.compile()
        state = create_initial_state({"role": "Data Analyst", "location": "Bangalore", "country": "in"})
        result = graph.invoke(state)

        assert len(result["jobs"]) == 2
        assert {j["id"] for j in result["jobs"]} == {"10", "11"}
    finally:
        set_adzuna_client(None)


def test_compact_tool_message_strips_bulky_postings() -> None:
    bulky = json.dumps(
        {
            "ok": True,
            "reported_total": 500,
            "fetched": 50,
            "postings": [{"id": str(i), "description": "x" * 2000} for i in range(50)],
        }
    )
    compacted = _compact_tool_message(ToolMessage(content=bulky, tool_call_id="call_1"))
    parsed = json.loads(str(compacted.content))
    assert parsed == {"ok": True, "fetched": 50, "reported_total": 500, "error": None}
    assert len(str(compacted.content)) < 200
