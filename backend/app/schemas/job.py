"""Normalized job posting schema."""

from pydantic import BaseModel, Field


class JobPosting(BaseModel):
    """Canonical representation of a single job posting."""

    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    company: str | None = None
    location: str | None = None
    description: str = ""
    salary_min: float | None = Field(default=None, ge=0)
    salary_max: float | None = Field(default=None, ge=0)
    salary_currency: str | None = None
    salary_period: str | None = None
    created_at: str | None = None
    source: str = "adzuna"
    url: str = Field(min_length=1)
    contract_type: str | None = None
    contract_time: str | None = None
