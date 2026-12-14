"""Phase 11 tests: full LangGraph workflow and JSON/Markdown report generation."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from langchain_core.messages import AIMessage
from langgraph.types import Command
from pydantic import ValidationError

from app.agent.graph import build_graph
from app.agent.nodes import BriefNarrative, ClarityAssessment, SearchPlan
from app.agent.state import create_initial_state
from app.config import Settings
from app.schemas.market_brief import HiringOutlook, Insight, MarketBrief
from app.services.report_writer import write_reports
from app.services.skill_analyzer import BatchSkillExtraction, PostingSkills
from app.tools.adzuna_client import AdzunaClient
from app.tools.jobs_search import set_adzuna_client


class _FullWorkflowFakeLLM:
    """Deterministic multi-stage fake LLM supporting structured outputs and tool calling."""

    def __init__(self) -> None:
        self._tool_round = 0

    def bind_tools(self, _tools: Any) -> "_FullWorkflowFakeLLM":
        return self

    def with_structured_output(self, schema: Any) -> Any:
        llm = self

        class _Structured:
            def invoke(self, messages: Any) -> Any:
                human_text = str(messages[-1][1])
                if schema is ClarityAssessment:
                    ambig = '"role": "Engineer"' in human_text or '"location": "Texas"' in human_text
                    return ClarityAssessment(
                        is_clear=not ambig,
                        missing_information=["engineering_discipline", "city"] if ambig else [],
                        questions=(
                            ["Which engineering discipline?", "Which city in Texas?"]
                            if ambig
                            else []
                        ),
                        normalized_country="us" if "Texas" in human_text or "Austin" in human_text else "in",
                    )
                if schema is SearchPlan:
                    return SearchPlan(
                        primary_query="Software Engineer" if "Software" in human_text else "Data Analyst",
                        location="Austin, TX" if "Austin" in human_text else "Bangalore",
                        country="us" if "Austin" in human_text else "in",
                    )
                if schema is BatchSkillExtraction:
                    return BatchSkillExtraction(
                        postings=[
                            PostingSkills(id="1", required_skills=["SQL", "Python"]),
                            PostingSkills(id="2", required_skills=["SQL", "Power BI"]),
                        ]
                    )
                if schema is BriefNarrative:
                    return BriefNarrative(
                        summary="Healthy demand with competitive compensation across active employers.",
                        insights=[
                            Insight(
                                finding="SQL appears in 100% of sampled postings.",
                                confidence="Medium",
                                supporting_postings=2,
                                explanation="Both postings explicitly require SQL.",
                            )
                        ],
                        suggested_job_title="Data Analyst (SQL & Python)",
                        hiring_outlook=HiringOutlook(
                            classification="Competitive",
                            reason="Multiple employers are actively hiring for the same profile.",
                        ),
                        assumptions=["Normalized to annual currency."],
                    )
                raise ValueError(f"Unexpected schema {schema}")

        return _Structured()

    def invoke(self, _messages: Any) -> AIMessage:
        self._tool_round += 1
        if self._tool_round == 1:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_jobs",
                        "args": {"query": "Data Analyst", "location": "Bangalore", "country": "in", "page": 1},
                        "id": "call_1",
                        "type": "tool_call",
                    }
                ],
            )
        return AIMessage(content="Fetched job postings.")


def _mock_adzuna_two_jobs() -> AdzunaClient:
    def handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "count": 2,
                "results": [
                    {
                        "id": "1",
                        "title": "Data Analyst",
                        "company": {"display_name": "Acme"},
                        "location": {"display_name": "Bangalore"},
                        "description": "SQL and Python required.",
                        "salary_min": 800000,
                        "salary_max": 1200000,
                        "created": "2026-12-10T10:00:00Z",
                        "redirect_url": "https://adzuna.in/ad/1",
                    },
                    {
                        "id": "2",
                        "title": "Data Analyst",
                        "company": {"display_name": "Beta"},
                        "location": {"display_name": "Bangalore"},
                        "description": "SQL and Power BI required.",
                        "salary_min": 900000,
                        "salary_max": 1300000,
                        "created": "2026-12-12T10:00:00Z",
                        "redirect_url": "https://adzuna.in/ad/2",
                    },
                ],
            },
        )

    return AdzunaClient(app_id="id", app_key="key", transport=httpx.MockTransport(handler))


def test_full_graph_clear_request_and_report_writing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    monkeypatch.setenv("MIN_POSTINGS", "2")
    monkeypatch.setattr("app.config.Settings.model_config", {**Settings.model_config, "env_file": None})

    set_adzuna_client(_mock_adzuna_two_jobs())
    try:
        graph = build_graph(llm=_FullWorkflowFakeLLM())
        config = {"configurable": {"thread_id": "e2e-clear"}}
        result = graph.invoke(
            create_initial_state({"role": "Data Analyst", "location": "Bangalore", "country": "in"}),
            config=config,
        )

        assert "__interrupt__" not in result
        assert result["status"] == "completed"
        brief = MarketBrief.model_validate(result["market_brief"])
        assert brief.demand_and_volume.total_postings == 2
        assert brief.compensation.median == 1050000.0

        json_path, md_path = write_reports(brief, output_dir=tmp_path)
        assert json_path.exists() and md_path.exists()
        assert "Talent Market Brief: Data Analyst" in md_path.read_text(encoding="utf-8")
        assert json.loads(json_path.read_text(encoding="utf-8"))["role"] == "Data Analyst"
    finally:
        set_adzuna_client(None)


def test_full_graph_ambiguous_interrupt_resume_and_api_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    monkeypatch.setenv("MIN_POSTINGS", "2")
    monkeypatch.setattr("app.config.Settings.model_config", {**Settings.model_config, "env_file": None})

    set_adzuna_client(_mock_adzuna_two_jobs())
    try:
        graph = build_graph(llm=_FullWorkflowFakeLLM())
        config = {"configurable": {"thread_id": "e2e-ambig"}}
        paused = graph.invoke(
            create_initial_state({"role": "Engineer", "location": "Texas"}),
            config=config,
        )
        assert "__interrupt__" in paused

        resumed = graph.invoke(
            Command(resume={"role": "Software Engineer", "location": "Austin, TX"}),
            config=config,
        )
        assert resumed["status"] == "completed"
        assert resumed["market_brief"]["run_notes"]["answers_received"]["role"] == "Software Engineer"
    finally:
        set_adzuna_client(None)

    # Complete API failure -> controlled failed status, no invented brief
    set_adzuna_client(AdzunaClient(app_id="", app_key=""))
    try:
        graph2 = build_graph(llm=_FullWorkflowFakeLLM())
        failed = graph2.invoke(
            create_initial_state({"role": "Data Analyst", "location": "Bangalore", "country": "in"}),
            config={"configurable": {"thread_id": "e2e-fail"}},
        )
        assert failed["status"] == "failed"
        assert failed["market_brief"] == {}
    finally:
        set_adzuna_client(None)


def test_write_reports_rejects_invalid_brief(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        write_reports({"role": "Data Analyst"}, output_dir=tmp_path)
