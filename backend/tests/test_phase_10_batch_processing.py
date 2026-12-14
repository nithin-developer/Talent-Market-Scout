"""Phase 10 tests: batch processing for >200 postings with exact raw-observation merging."""

from typing import Any

from app.schemas.job import JobPosting
from app.services.batch_analyzer import analyze_in_batches
from app.services.market_analyzer import analyze_market_data


class _FailingLLM:
    """Forces deterministic keyword fallback so 450-posting test runs offline."""

    def with_structured_output(self, _schema: Any) -> "_FailingLLM":
        return self

    def invoke(self, _messages: Any) -> Any:
        raise RuntimeError("offline test")


def _generate_synthetic_postings(count: int) -> list[JobPosting]:
    postings: list[JobPosting] = []
    for i in range(count):
        sal_min = 600000 + (i % 15) * 50000
        sal_max = sal_min + 200000
        desc = "SQL and Python required." if i % 2 == 0 else "SQL, Excel, and Power BI."
        postings.append(
            JobPosting(
                id=f"job-{i}",
                title="Data Analyst",
                company=f"Employer-{i % 40}",
                location="Bangalore",
                description=desc,
                salary_min=float(sal_min),
                salary_max=float(sal_max),
                salary_currency="INR",
                salary_period="year",
                created_at="2026-12-10T10:00:00Z",
                url=f"https://example.com/jobs/{i}",
            )
        )
    return postings


def test_batch_analyzer_splits_450_postings_and_matches_single_pass() -> None:
    postings = _generate_synthetic_postings(450)
    offline_llm = _FailingLLM()

    batched = analyze_in_batches(
        postings,
        preferred_currency="INR",
        batch_size=200,
        llm=offline_llm,
    )
    single_pass = analyze_market_data(
        postings,
        preferred_currency="INR",
        llm=offline_llm,
    )

    assert batched["batch_count"] == 3
    assert batched["batch_sizes"] == [200, 200, 50]
    assert batched["demand_and_volume"] == single_pass["demand_and_volume"]
    assert batched["compensation"] == single_pass["compensation"]
    assert batched["skills"] == single_pass["skills"]
