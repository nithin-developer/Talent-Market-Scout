"""Phase 6 tests: LangGraph interrupt() pause and Command(resume=...) on InMemorySaver."""

from functools import partial
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from app.agent.nodes import ClarityAssessment, assess_clarity, clarify_request, validate_request
from app.agent.routing import route_clarity
from app.agent.state import AgentState, create_initial_state


class _DynamicClarityLLM:
    """Fake LLM that evaluates clarity dynamically from the current request."""

    def with_structured_output(self, _schema: Any) -> "_DynamicClarityLLM":
        return self

    def invoke(self, messages: Any) -> ClarityAssessment:
        human_msg = str(messages[-1][1])
        is_generic_engineer = '"role": "Engineer"' in human_msg
        is_texas_only = '"location": "Texas"' in human_msg

        missing: list[str] = []
        questions: list[str] = []
        if is_generic_engineer:
            missing.append("engineering_discipline")
            questions.append("Which engineering discipline?")
        if is_texas_only:
            missing.append("specific_location")
            questions.append("Which city in Texas, or entire Texas?")

        return ClarityAssessment(
            is_clear=len(missing) == 0,
            missing_information=missing,
            questions=questions,
            normalized_country="us" if "Texas" in human_msg or "Austin" in human_msg else "in",
        )


def _build_hitl_test_graph() -> Any:
    def _plan_stub(state: AgentState) -> dict[str, Any]:
        return {"status": "completed", "search_plan": {"query": state["request"]["role"]}}

    builder = StateGraph(AgentState)
    builder.add_node("validate_request", validate_request)
    builder.add_node("assess_clarity", partial(assess_clarity, llm=_DynamicClarityLLM()))
    builder.add_node("clarify_request", clarify_request)
    builder.add_node("plan_search", _plan_stub)

    builder.add_edge(START, "validate_request")
    builder.add_edge("validate_request", "assess_clarity")
    builder.add_conditional_edges(
        "assess_clarity",
        route_clarity,
        {"plan_search": "plan_search", "clarify_request": "clarify_request"},
    )
    builder.add_edge("clarify_request", "assess_clarity")
    builder.add_edge("plan_search", END)
    return builder.compile(checkpointer=InMemorySaver())


def test_clear_request_skips_interrupt() -> None:
    graph = _build_hitl_test_graph()
    config = {"configurable": {"thread_id": "thread-clear-1"}}
    result = graph.invoke(
        create_initial_state({"role": "Data Analyst", "location": "Bangalore", "country": "in"}),
        config=config,
    )
    assert "__interrupt__" not in result
    assert result["status"] == "completed"
    assert result["search_plan"] == {"query": "Data Analyst"}


def test_ambiguous_request_pauses_and_resumes_same_thread() -> None:
    graph = _build_hitl_test_graph()
    config = {"configurable": {"thread_id": "thread-ambig-1"}}

    paused = graph.invoke(
        create_initial_state({"role": "Engineer", "location": "Texas", "seniority": "Senior"}),
        config=config,
    )
    assert "__interrupt__" in paused
    payload = paused["__interrupt__"][0].value
    assert payload["type"] == "clarification"
    assert len(payload["questions"]) == 2

    resumed = graph.invoke(
        Command(resume={"role": "Software Engineer", "location": "Austin, TX"}),
        config=config,
    )
    assert "__interrupt__" not in resumed
    assert resumed["status"] == "completed"
    # Original seniority preserved while clarified fields merged
    assert resumed["request"]["seniority"] == "Senior"
    assert resumed["request"]["role"] == "Software Engineer"
    assert resumed["request"]["location"] == "Austin, TX"
    assert resumed["clarification_answers"]["role"] == "Software Engineer"


def test_vague_clarification_reprompts_for_remaining_info() -> None:
    graph = _build_hitl_test_graph()
    config = {"configurable": {"thread_id": "thread-vague-1"}}

    first_pause = graph.invoke(
        create_initial_state({"role": "Engineer", "location": "Texas"}),
        config=config,
    )
    assert "__interrupt__" in first_pause

    # User clarifies role only, leaving Texas ambiguous
    second_pause = graph.invoke(
        Command(resume={"role": "Mechanical Engineer"}),
        config=config,
    )
    assert "__interrupt__" in second_pause
    payload2 = second_pause["__interrupt__"][0].value
    assert payload2["missing_information"] == ["specific_location"]

    final = graph.invoke(
        Command(resume={"location": "Houston, TX"}),
        config=config,
    )
    assert "__interrupt__" not in final
    assert final["status"] == "completed"
    assert final["request"]["role"] == "Mechanical Engineer"
    assert final["request"]["location"] == "Houston, TX"
