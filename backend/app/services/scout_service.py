"""Shared orchestration service used by both the CLI and FastAPI routes."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from pydantic import BaseModel, Field

from app.agent.graph import build_graph
from app.agent.state import HiringRequest, create_initial_state
from app.services.report_writer import write_reports


class ScoutExecutionResult(BaseModel):
    """Normalized execution state returned to CLI and API callers."""

    run_id: str
    status: Literal["interrupted", "completed", "failed"]
    interrupt_payload: dict[str, Any] | None = None
    market_brief: dict[str, Any] | None = None
    errors: list[str] = Field(default_factory=list)
    run_notes: list[str] = Field(default_factory=list)
    report_paths: tuple[str, str] | None = None


class ScoutService:
    """Manages LangGraph runs, checkpoints, pause/resume, and report persistence."""

    def __init__(self, *, llm: Any | None = None, checkpointer: Any | None = None) -> None:
        self._checkpointer = checkpointer or InMemorySaver()
        self._graph = build_graph(llm=llm, checkpointer=self._checkpointer)
        self._sessions: dict[str, ScoutExecutionResult] = {}

    def start_analysis(
        self,
        request: HiringRequest,
        *,
        run_id: str | None = None,
        output_dir: Path | str = "reports",
    ) -> ScoutExecutionResult:
        """Start a new Talent Market Scout run and return its state."""
        init_state = create_initial_state(request, run_id=run_id)
        tid = init_state["run_id"]
        config = {"configurable": {"thread_id": tid}}

        try:
            raw = self._graph.invoke(init_state, config=config)
        except Exception as exc:
            res = ScoutExecutionResult(
                run_id=tid,
                status="failed",
                errors=[f"Unhandled graph execution error: {exc}"],
            )
            self._sessions[tid] = res
            return res

        return self._finalize_result(tid, raw, output_dir=output_dir)

    def resume_analysis(
        self,
        run_id: str,
        answers: dict[str, str] | str,
        *,
        output_dir: Path | str = "reports",
    ) -> ScoutExecutionResult:
        """Resume an interrupted run on its existing thread_id."""
        config = {"configurable": {"thread_id": run_id}}
        try:
            raw = self._graph.invoke(Command(resume=answers), config=config)
        except Exception as exc:
            res = ScoutExecutionResult(
                run_id=run_id,
                status="failed",
                errors=[f"Unhandled resume error: {exc}"],
            )
            self._sessions[run_id] = res
            return res

        return self._finalize_result(run_id, raw, output_dir=output_dir)

    def get_status(self, run_id: str) -> ScoutExecutionResult | None:
        """Return the latest recorded execution result for run_id."""
        return self._sessions.get(run_id)

    def _finalize_result(
        self,
        run_id: str,
        raw: dict[str, Any],
        *,
        output_dir: Path | str,
    ) -> ScoutExecutionResult:
        if "__interrupt__" in raw and raw["__interrupt__"]:
            payload = raw["__interrupt__"][0].value
            res = ScoutExecutionResult(
                run_id=run_id,
                status="interrupted",
                interrupt_payload=payload if isinstance(payload, dict) else {"value": payload},
                errors=list(raw.get("errors", [])),
                run_notes=list(raw.get("run_notes", [])),
            )
            self._sessions[run_id] = res
            return res

        if raw.get("status") == "failed" or not raw.get("market_brief"):
            res = ScoutExecutionResult(
                run_id=run_id,
                status="failed",
                errors=list(raw.get("errors", [])) or ["Analysis failed without a market brief."],
                run_notes=list(raw.get("run_notes", [])),
            )
            self._sessions[run_id] = res
            return res

        brief = raw["market_brief"]
        json_path, md_path = write_reports(brief, output_dir=output_dir)
        res = ScoutExecutionResult(
            run_id=run_id,
            status="completed",
            market_brief=brief,
            errors=list(raw.get("errors", [])),
            run_notes=list(raw.get("run_notes", [])),
            report_paths=(str(json_path), str(md_path)),
        )
        self._sessions[run_id] = res
        return res
