"""Pydantic request and response schemas for the FastAPI endpoints."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class AnalysisStartRequest(BaseModel):
    role: str = Field(min_length=1)
    location: str = Field(min_length=1)
    country: str | None = None
    seniority: str | None = None
    work_mode: str | None = None
    currency: str | None = None
    employment_type: str | None = None


class AnalysisResumeRequest(BaseModel):
    answers: dict[str, str] | str


class AnalysisStatusResponse(BaseModel):
    run_id: str
    status: Literal["interrupted", "completed", "failed"]
    interrupt_payload: dict[str, Any] | None = None
    market_brief: dict[str, Any] | None = None
    errors: list[str] = Field(default_factory=list)
    run_notes: list[str] = Field(default_factory=list)
    report_paths: tuple[str, str] | None = None


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model: str
    app_env: str
