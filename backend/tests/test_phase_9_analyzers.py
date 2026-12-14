"""Phase 9 tests: demand, salary, skill, and market analyzers."""

from datetime import datetime, timezone
from typing import Any

from app.schemas.job import JobPosting
from app.services.demand_analyzer import analyze_demand
from app.services.market_analyzer import analyze_market_data
from app.services.salary_analyzer import analyze_compensation, calculate_salary_statistics
from app.services.skill_analyzer import BatchSkillExtraction, PostingSkills, analyze_skills


class _FakeSkillLLM:
    def __init__(self, response: BatchSkillExtraction | None = None, exc: Exception | None = None) -> None:
        self._response = response
        self._exc = exc

    def with_structured_output(self, _schema: Any) -> "_FakeSkillLLM":
        return self

    def invoke(self, _messages: Any) -> Any:
        if self._exc is not None:
            raise self._exc
        return self._response


def test_demand_analyzer_counts_and_recency() -> None:
    now = datetime(2026, 12, 14, 12, 0, 0, tzinfo=timezone.utc)
    jobs = [
        JobPosting(
            id="1",
            title="Data Analyst",
            company="Alpha",
            created_at="2026-12-12T10:00:00Z",  # 2 days ago
            url="https://example.com/1",
        ),
        JobPosting(
            id="2",
            title="Data Analyst",
            company="Alpha",
            created_at="2026-11-25T10:00:00Z",  # 19 days ago
            url="https://example.com/2",
        ),
        JobPosting(
            id="3",
            title="BI Analyst",
            company="Beta",
            created_at="2026-10-01T10:00:00Z",  # >30 days ago
            url="https://example.com/3",
        ),
    ]
    res = analyze_demand(jobs, now=now)
    assert res["total_postings"] == 3
    assert res["unique_employers"] == 2
    assert res["postings_last_7_days"] == 1
    assert res["postings_last_30_days"] == 2
    assert res["top_employers"][0] == {"name": "Alpha", "posting_count": 2}


def test_salary_analyzer_missing_and_mixed_currencies() -> None:
    empty_stats = calculate_salary_statistics([], total_postings=5)
    assert empty_stats["salary_available"] is False
    assert empty_stats["median"] is None

    jobs = [
        JobPosting(
            id="1",
            title="DA",
            salary_min=800000,
            salary_max=1000000,
            salary_currency="INR",
            salary_period="year",
            url="https://example.com/1",
        ),
        JobPosting(
            id="2",
            title="DA",
            salary_min=1000000,
            salary_max=1400000,
            salary_currency="INR",
            salary_period="year",
            url="https://example.com/2",
        ),
        JobPosting(
            id="3",
            title="DA",
            salary_min=100,
            salary_max=120,
            salary_currency="USD",
            salary_period="hour",
            url="https://example.com/3",
        ),
        JobPosting(id="4", title="DA", url="https://example.com/4"),
    ]
    comp, notes = analyze_compensation(jobs)
    assert comp["salary_available"] is True
    assert comp["currency"] == "INR"
    assert comp["period"] == "year"
    assert comp["disclosed_count"] == 2  # USD/hour excluded, not mixed!
    assert comp["minimum"] == 900000.0
    assert comp["maximum"] == 1200000.0
    assert comp["median"] == 1050000.0
    assert len(notes) == 1


def test_skill_analyzer_canonicalizes_grounds_and_deduplicates_per_posting() -> None:
    jobs = [
        JobPosting(
            id="1",
            title="Data Analyst",
            description="Strong SQL, Postgres, and MS Excel required. Python is a plus.",
            url="https://example.com/1",
        ),
        JobPosting(
            id="2",
            title="Analytics Engineer",
            description="Must know PostgreSQL and SQL.",
            url="https://example.com/2",
        ),
    ]
    fake_llm = _FakeSkillLLM(
        BatchSkillExtraction(
            postings=[
                PostingSkills(
                    id="1",
                    required_skills=["SQL", "postgres", "PostgreSQL", "MS Excel", "Rust"],  # Rust is hallucinated!
                    preferred_skills=["Python", "SQL"],  # SQL already in required -> count once
                ),
                PostingSkills(
                    id="2",
                    required_skills=["PostgreSQL", "SQL"],
                    preferred_skills=[],
                ),
            ]
        )
    )
    skills = analyze_skills(jobs, llm=fake_llm)
    by_name = {s["skill"]: s for s in skills}

    assert by_name["SQL"]["count"] == 2
    assert by_name["PostgreSQL"]["count"] == 2
    assert by_name["Excel"]["count"] == 1
    assert by_name["Python"]["count"] == 1
    assert by_name["Python"]["category"] == "preferred"
    assert "Rust" not in by_name


def test_market_analyzer_fallback_when_llm_fails() -> None:
    jobs = [
        JobPosting(
            id="1",
            title="Data Analyst",
            company="Acme",
            description="Looking for Python and SQL skills.",
            url="https://example.com/1",
        )
    ]
    analysis = analyze_market_data(jobs, llm=_FakeSkillLLM(exc=RuntimeError("LLM down")))
    assert analysis["demand_and_volume"]["total_postings"] == 1
    assert analysis["compensation"]["salary_available"] is False
    skill_names = {s["skill"] for s in analysis["skills"]}
    assert {"Python", "SQL"}.issubset(skill_names)
    assert len(analysis["evidence_urls"]) == 1
