"""Complete LangGraph StateGraph assembly for the Talent Market Scout."""

from __future__ import annotations

from functools import partial
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from app.agent.nodes import (
    analyze_market,
    assess_clarity,
    broaden_search,
    clarify_request,
    collect_and_dedupe,
    evaluate_postings,
    fail_run,
    generate_brief,
    plan_search,
    search_agent,
    validate_request,
)
from app.agent.routing import route_clarity, route_sufficiency
from app.agent.state import AgentState
from app.tools.jobs_search import search_jobs


def build_graph(*, llm: Any | None = None, checkpointer: Any | None = None) -> Any:
    """Compile the full Talent Market Scout LangGraph workflow."""
    builder = StateGraph(AgentState)

    builder.add_node("validate_request", validate_request)
    builder.add_node("assess_clarity", partial(assess_clarity, llm=llm))
    builder.add_node("clarify_request", clarify_request)
    builder.add_node("plan_search", partial(plan_search, llm=llm))
    builder.add_node("search_agent", partial(search_agent, llm=llm))
    builder.add_node("tools", ToolNode([search_jobs]))
    builder.add_node("collect_and_dedupe", collect_and_dedupe)
    builder.add_node("evaluate_postings", evaluate_postings)
    builder.add_node("broaden_search", broaden_search)
    builder.add_node("analyze_market", partial(analyze_market, llm=llm))
    builder.add_node("generate_brief", partial(generate_brief, llm=llm))
    builder.add_node("fail_run", fail_run)

    builder.add_edge(START, "validate_request")
    builder.add_edge("validate_request", "assess_clarity")

    builder.add_conditional_edges(
        "assess_clarity",
        route_clarity,
        {"plan_search": "plan_search", "clarify_request": "clarify_request"},
    )
    builder.add_edge("clarify_request", "assess_clarity")

    builder.add_edge("plan_search", "search_agent")
    builder.add_conditional_edges(
        "search_agent",
        tools_condition,
        {"tools": "tools", "__end__": "collect_and_dedupe"},
    )
    builder.add_edge("tools", "search_agent")
    builder.add_edge("collect_and_dedupe", "evaluate_postings")

    builder.add_conditional_edges(
        "evaluate_postings",
        route_sufficiency,
        {
            "analyze_market": "analyze_market",
            "broaden_search": "broaden_search",
            "fail_run": "fail_run",
        },
    )
    builder.add_edge("broaden_search", "search_agent")
    builder.add_edge("analyze_market", "generate_brief")
    builder.add_edge("generate_brief", END)
    builder.add_edge("fail_run", END)

    return builder.compile(checkpointer=checkpointer or InMemorySaver())
