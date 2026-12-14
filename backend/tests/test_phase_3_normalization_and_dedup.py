"""Phase 3 tests: job normalization and 3-tier deduplication."""

from app.schemas.job import JobPosting
from app.services.deduplicator import canonicalize_url, deduplicate_jobs
from app.services.job_normalizer import normalize_adzuna_record, normalize_adzuna_results


def test_normalize_adzuna_record_cleans_text_and_fields() -> None:
    raw = {
        "id": "1001",
        "title": "  Senior <b>Data</b> Analyst  ",
        "company": {"display_name": "  Rentomojo &amp; Co  "},
        "location": {"display_name": "Bangalore, Karnataka"},
        "description": "SQL   and\n\nPython   required. <br>Power BI.",
        "salary_min": 1000000,
        "salary_max": 800000,  # reversed on purpose to test swap
        "created": "2026-11-06T08:53:55Z",
        "redirect_url": "https://www.adzuna.in/land/ad/1001",
    }
    job = normalize_adzuna_record(raw, country="in")
    assert job is not None
    assert job.title == "Senior Data Analyst"
    assert job.company == "Rentomojo & Co"
    assert job.description == "SQL and Python required. Power BI."
    assert job.salary_min == 800000.0
    assert job.salary_max == 1000000.0
    assert job.salary_currency == "INR"
    assert job.salary_period == "year"
    assert job.created_at == "2026-11-06T08:53:55Z"


def test_normalize_salary_period_conversion_and_missing() -> None:
    hourly = normalize_adzuna_record(
        {
            "id": "2",
            "title": "Data Analyst",
            "salary_min": 50,
            "salary_max": 60,
            "salary_period": "hour",
            "redirect_url": "https://example.com/2",
        },
        country="us",
    )
    assert hourly is not None
    assert hourly.salary_currency == "USD"
    assert hourly.salary_period == "year"
    assert hourly.salary_min == 50 * 2080
    assert hourly.salary_max == 60 * 2080

    monthly = normalize_adzuna_record(
        {
            "id": "3",
            "title": "Data Analyst",
            "salary_min": 100000,
            "salary_period": "month",
            "redirect_url": "https://example.com/3",
        },
        country="in",
    )
    assert monthly is not None
    assert monthly.salary_min == 1200000.0
    assert monthly.salary_max is None

    no_sal = normalize_adzuna_record(
        {
            "id": "4",
            "title": "Data Analyst",
            "salary_min": 0,
            "redirect_url": "https://example.com/4",
        },
        country="in",
    )
    assert no_sal is not None
    assert no_sal.salary_min is None
    assert no_sal.salary_currency is None


def test_normalize_adzuna_results_rejects_malformed_records() -> None:
    records = [
        {"id": "", "title": "No ID", "redirect_url": "https://example.com/1"},
        {"id": "1", "title": "   ", "redirect_url": "https://example.com/1"},
        {"id": "2", "title": "No URL"},
        "not-a-dict",
        {"id": "5", "title": "Valid Role", "redirect_url": "https://example.com/5"},
    ]
    jobs = normalize_adzuna_results(records, country="in")  # type: ignore[arg-type]
    assert len(jobs) == 1
    assert jobs[0].id == "5"


def test_canonicalize_url_strips_tracking_params() -> None:
    u1 = canonicalize_url("HTTPS://www.Adzuna.in/land/ad/123/?utm_source=x&se=abc&page=2")
    u2 = canonicalize_url("https://www.adzuna.in/land/ad/123?page=2&adref=xyz")
    assert u1 == u2 == "https://www.adzuna.in/land/ad/123?page=2"


def test_deduplicate_jobs_three_tiers_and_non_aggressive() -> None:
    jobs = [
        # Original
        JobPosting(
            id="1",
            title="Data Analyst",
            company="Acme",
            location="Bangalore",
            url="https://adzuna.in/ad/1?se=aaa",
        ),
        # Tier 1 dup: same source+id
        JobPosting(
            id="1",
            title="Data Analyst",
            company="Acme",
            location="Bangalore",
            url="https://adzuna.in/ad/1-other",
        ),
        # Tier 2 dup: same canonical URL
        JobPosting(
            id="2",
            title="Data Analyst",
            company="Acme",
            location="Mumbai",
            url="https://adzuna.in/ad/1?utm_medium=cpc",
        ),
        # Tier 3 dup: different id & url, same normalized (company, title, location)
        JobPosting(
            id="3",
            title="Data Analyst!",
            company="Acme ",
            location="Bangalore",
            url="https://adzuna.in/ad/3",
        ),
        # NOT a duplicate: same company & title, DIFFERENT location
        JobPosting(
            id="4",
            title="Data Analyst",
            company="Acme",
            location="Hyderabad",
            url="https://adzuna.in/ad/4",
        ),
        # NOT a duplicate: missing location -> do not aggressively merge
        JobPosting(
            id="5",
            title="Data Analyst",
            company="Acme",
            location=None,
            url="https://adzuna.in/ad/5",
        ),
    ]

    unique = deduplicate_jobs(jobs)
    assert [j.id for j in unique] == ["1", "4", "5"]
