"""Phase 4 tests: typed LangGraph state and strict MarketBrief Pydantic schemas."""

import pytest
from pydantic import ValidationError

from app.agent.state import HiringRequest, create_initial_state
from app.schemas.market_brief import (
    CompensationAnalysis,
    DemandAndVolume,
    EmployerCount,
    HiringOutlook,
    Insight,
    MarketBrief,
    Recommendations,
    RunNotes,
    SalaryBand,
    SkillFrequency,
)


def _sample_brief_payload() -> dict:
    return {
        "role": "Data Analyst",
        "location": "Bangalore",
        "summary": "Strong demand for Data Analysts in Bangalore across tech and e-commerce.",
        "demand_and_volume": {
            "total_postings": 85,
            "unique_employers": 45,
            "postings_last_7_days": 20,
            "postings_last_30_days": 70,
            "top_employers": [{"name": "Rentomojo", "posting_count": 5}],
        },
        "compensation": {
            "salary_available": True,
            "disclosed_count": 40,
            "disclosure_rate": 0.47,
            "currency": "INR",
            "period": "year",
            "minimum": 600000.0,
            "p25": 800000.0,
            "median": 1000000.0,
            "p75": 1300000.0,
            "maximum": 1800000.0,
        },
        "skills": [
            {"skill": "SQL", "count": 72, "percentage": 84.7, "category": "required"},
            {"skill": "Python", "count": 60, "percentage": 70.6, "category": "required"},
        ],
        "insights": [
            {
                "finding": "SQL is required in 85% of postings.",
                "confidence": "High",
                "supporting_postings": 72,
                "explanation": "72 of 85 unique postings explicitly list SQL.",
            }
        ],
        "recommendations": {
            "suggested_job_title": "Data Analyst (SQL & Python)",
            "salary_band": {
                "currency": "INR",
                "period": "year",
                "minimum": 800000.0,
                "median": 1000000.0,
                "maximum": 1300000.0,
            },
            "priority_skills": ["SQL", "Python", "Power BI"],
        },
        "hiring_outlook": {
            "classification": "Competitive",
            "reason": "45 employers are competing for mid-level analytics talent.",
        },
        "run_notes": {
            "run_id": "run-test123",
            "timestamp": "2026-12-14T15:00:00Z",
            "questions_asked": [],
            "answers_received": {},
            "postings_analyzed": 85,
            "assumptions": ["Annualized salaries in INR."],
            "limitations": [],
        },
    }


def test_create_initial_state_populates_defaults() -> None:
    req: HiringRequest = {"role": "Data Analyst", "location": "Bangalore", "country": "in"}
    state = create_initial_state(req, run_id="run-abc")

    assert state["run_id"] == "run-abc"
    assert state["status"] == "running"
    assert state["request"]["role"] == "Data Analyst"
    assert state["jobs"] == []
    assert state["search_attempt"] == 0
    assert state["started_at"].endswith("Z")


def test_market_brief_validates_complete_payload() -> None:
    brief = MarketBrief.model_validate(_sample_brief_payload())
    assert brief.role == "Data Analyst"
    assert brief.hiring_outlook.classification == "Competitive"
    assert brief.demand_and_volume.top_employers[0] == EmployerCount(
        name="Rentomojo", posting_count=5
    )


def test_market_brief_rejects_invalid_enums_and_bounds() -> None:
    with pytest.raises(ValidationError):
        Insight(
            finding="Test",
            confidence="VeryHigh",  # type: ignore[arg-type]
            supporting_postings=10,
            explanation="Invalid confidence level.",
        )

    with pytest.raises(ValidationError):
        HiringOutlook(
            classification="Impossible",  # type: ignore[arg-type]
            reason="Invalid outlook.",
        )

    with pytest.raises(ValidationError):
        SalaryBand(currency="INR", period="year", minimum=1500000, median=1000000, maximum=1200000)

    with pytest.raises(ValidationError):
        CompensationAnalysis(
            salary_available=True,
            disclosed_count=10,
            disclosure_rate=1.5,
        )

    with pytest.raises(ValidationError):
        SkillFrequency(skill="SQL", count=0, percentage=10.0)

    with pytest.raises(ValidationError):
        DemandAndVolume(
            total_postings=-1,
            unique_employers=0,
            postings_last_7_days=0,
            postings_last_30_days=0,
        )

    with pytest.raises(ValidationError):
        RunNotes(postings_analyzed=-5)

    with pytest.raises(ValidationError):
        Recommendations(
            suggested_job_title="Analyst",
            salary_band=SalaryBand(currency="INR", period="year"),
            priority_skills=[],
        ).model_copy(update={"suggested_job_title": ""})
        Recommendations(
            suggested_job_title="",
            salary_band=SalaryBand(currency="INR", period="year"),
        )
