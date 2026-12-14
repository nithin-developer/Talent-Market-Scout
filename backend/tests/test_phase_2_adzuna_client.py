"""Phase 2 tests: JobPosting schema and Adzuna HTTPX client."""

import httpx
import pytest
from pydantic import ValidationError

from app.schemas.job import JobPosting
from app.tools.adzuna_client import (
    AdzunaAuthError,
    AdzunaClient,
    AdzunaClientError,
    AdzunaRateLimitError,
)


def test_job_posting_schema_validation() -> None:
    job = JobPosting(
        id="12345",
        title="Data Analyst",
        company="Acme Corp",
        location="Bangalore",
        description="SQL and Python required.",
        salary_min=800000.0,
        salary_max=1200000.0,
        salary_currency="INR",
        salary_period="year",
        created_at="2026-12-01T10:00:00Z",
        url="https://www.adzuna.in/jobs/details/12345",
    )
    assert job.source == "adzuna"
    assert job.salary_min == 800000.0

    with pytest.raises(ValidationError):
        JobPosting(id="", title="Data Analyst", url="https://example.com")


def test_adzuna_client_requires_credentials() -> None:
    client = AdzunaClient(app_id="", app_key="")
    with pytest.raises(AdzunaAuthError):
        client.search_jobs(query="Data Analyst", location="Bangalore", country="in")


def test_adzuna_client_success_returns_raw_payload() -> None:
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(
            200,
            json={
                "count": 142,
                "results": [
                    {
                        "id": "999",
                        "title": "Data Analyst",
                        "company": {"display_name": "Joveo"},
                        "location": {"display_name": "Bangalore"},
                        "description": "Analyze hiring data.",
                        "redirect_url": "https://www.adzuna.in/land/ad/999",
                    }
                ],
            },
        )

    client = AdzunaClient(
        app_id="test-id",
        app_key="test-key",
        transport=httpx.MockTransport(handler),
    )
    payload = client.search_jobs(query="Data Analyst", location="Bangalore", country="in", page=1)

    assert payload["count"] == 142
    assert len(payload["results"]) == 1
    assert "/in/search/1" in seen_urls[0]
    assert "what=Data+Analyst" in seen_urls[0]
    assert "where=Bangalore" in seen_urls[0]


def test_adzuna_client_retries_429_then_succeeds() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, text="rate limit")
        return httpx.Response(200, json={"count": 1, "results": [{"id": "1"}]})

    client = AdzunaClient(
        app_id="test-id",
        app_key="test-key",
        transport=httpx.MockTransport(handler),
    )
    payload = client.search_jobs(query="Data Analyst", country="in")
    assert attempts == 2
    assert len(payload["results"]) == 1


def test_adzuna_client_exhausted_429_raises_rate_limit_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="rate limit")

    client = AdzunaClient(
        app_id="test-id",
        app_key="test-key",
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(AdzunaRateLimitError):
        client.search_jobs(query="Data Analyst", country="in")


def test_adzuna_client_timeout_and_malformed_json() -> None:
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    timeout_client = AdzunaClient(
        app_id="test-id",
        app_key="test-key",
        transport=httpx.MockTransport(timeout_handler),
    )
    with pytest.raises(AdzunaClientError):
        timeout_client.search_jobs(query="Data Analyst", country="in")

    def bad_json_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="not-json")

    bad_client = AdzunaClient(
        app_id="test-id",
        app_key="test-key",
        transport=httpx.MockTransport(bad_json_handler),
    )
    with pytest.raises(AdzunaClientError):
        bad_client.search_jobs(query="Data Analyst", country="in")
