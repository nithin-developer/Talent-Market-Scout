"""Strict Pydantic v2 schemas for the final MarketBrief output."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class EmployerCount(BaseModel):
    name: str = Field(min_length=1)
    posting_count: int = Field(ge=1)


class DemandAndVolume(BaseModel):
    total_postings: int = Field(ge=0)
    unique_employers: int = Field(ge=0)
    postings_last_7_days: int = Field(ge=0)
    postings_last_30_days: int = Field(ge=0)
    top_employers: list[EmployerCount] = Field(default_factory=list)


class CompensationAnalysis(BaseModel):
    salary_available: bool
    disclosed_count: int = Field(ge=0)
    disclosure_rate: float = Field(ge=0.0, le=1.0)
    currency: str | None = None
    period: Literal["year", "month"] | None = None
    minimum: float | None = Field(default=None, ge=0)
    p25: float | None = Field(default=None, ge=0)
    median: float | None = Field(default=None, ge=0)
    p75: float | None = Field(default=None, ge=0)
    maximum: float | None = Field(default=None, ge=0)


class SkillFrequency(BaseModel):
    skill: str = Field(min_length=1)
    count: int = Field(ge=1)
    percentage: float = Field(ge=0.0, le=100.0)
    category: Literal["required", "preferred", "general"] = "general"


class Insight(BaseModel):
    finding: str = Field(min_length=1)
    confidence: Literal["High", "Medium", "Low"]
    supporting_postings: int = Field(ge=0)
    explanation: str = Field(min_length=1)


class SalaryBand(BaseModel):
    currency: str = Field(min_length=1)
    period: Literal["year", "month"]
    minimum: float | None = Field(default=None, ge=0)
    median: float | None = Field(default=None, ge=0)
    maximum: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _validate_band_order(self) -> SalaryBand:
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError("SalaryBand minimum cannot exceed maximum.")
        if self.median is not None:
            if self.minimum is not None and self.median < self.minimum:
                raise ValueError("SalaryBand median cannot be less than minimum.")
            if self.maximum is not None and self.median > self.maximum:
                raise ValueError("SalaryBand median cannot exceed maximum.")
        return self


class Recommendations(BaseModel):
    suggested_job_title: str = Field(min_length=1)
    salary_band: SalaryBand
    priority_skills: list[str] = Field(default_factory=list)


class HiringOutlook(BaseModel):
    classification: Literal["Favourable", "Competitive", "Hard to fill"]
    reason: str = Field(min_length=1)


class RunNotes(BaseModel):
    run_id: str = ""
    timestamp: str = ""
    questions_asked: list[str] = Field(default_factory=list)
    answers_received: dict[str, str] = Field(default_factory=dict)
    postings_analyzed: int = Field(ge=0)
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    role: str = Field(min_length=1)
    location: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    demand_and_volume: DemandAndVolume
    compensation: CompensationAnalysis
    skills: list[SkillFrequency] = Field(default_factory=list)
    insights: list[Insight] = Field(default_factory=list)
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
