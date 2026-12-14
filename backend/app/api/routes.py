"""FastAPI route handlers delegating to ScoutService."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status

from app.agent.state import HiringRequest
from app.api.schemas import (
    AnalysisResumeRequest,
    AnalysisStartRequest,
    AnalysisStatusResponse,
    HealthResponse,
)
from app.config import get_settings
from app.services.scout_service import ScoutExecutionResult, ScoutService

router = APIRouter(prefix="/api/v1", tags=["talent-scout"])


@lru_cache(maxsize=1)
def get_scout_service() -> ScoutService:
    """Return a shared ScoutService instance preserving InMemorySaver checkpoints."""
    return ScoutService()


def _to_response(res: ScoutExecutionResult) -> AnalysisStatusResponse:
    return AnalysisStatusResponse(
        run_id=res.run_id,
        status=res.status,
        interrupt_payload=res.interrupt_payload,
        market_brief=res.market_brief,
        errors=res.errors,
        run_notes=res.run_notes,
        report_paths=res.report_paths,
    )


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    cfg = get_settings()
    return HealthResponse(status="ok", model=cfg.nvidia_model, app_env=cfg.app_env)


@router.post("/analysis", response_model=AnalysisStatusResponse)
def start_analysis(
    body: AnalysisStartRequest,
    service: ScoutService = Depends(get_scout_service),
) -> AnalysisStatusResponse:
    req: HiringRequest = {
        k: v
        for k, v in body.model_dump().items()
        if isinstance(v, str) and v.strip()
    }  # type: ignore[assignment]
    res = service.start_analysis(req)
    return _to_response(res)


@router.post("/analysis/{run_id}/resume", response_model=AnalysisStatusResponse)
def resume_analysis(
    run_id: str,
    body: AnalysisResumeRequest,
    service: ScoutService = Depends(get_scout_service),
) -> AnalysisStatusResponse:
    existing = service.get_status(run_id)
    if existing is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis run '{run_id}' not found.",
        )
    if existing.status != "interrupted":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Analysis run '{run_id}' is '{existing.status}', not awaiting clarification.",
        )
    res = service.resume_analysis(run_id, body.answers)
    return _to_response(res)


@router.get("/analysis/{run_id}/status", response_model=AnalysisStatusResponse)
def get_analysis_status(
    run_id: str,
    service: ScoutService = Depends(get_scout_service),
) -> AnalysisStatusResponse:
    existing = service.get_status(run_id)
    if existing is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis run '{run_id}' not found.",
        )
    return _to_response(existing)


@router.get("/analysis/{run_id}/report")
def get_analysis_report(
    run_id: str,
    service: ScoutService = Depends(get_scout_service),
) -> dict[str, Any]:
    existing = service.get_status(run_id)
    if existing is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis run '{run_id}' not found.",
        )
    if existing.status != "completed" or not existing.market_brief:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Report not ready; run '{run_id}' status is '{existing.status}'.",
        )
    return existing.market_brief
