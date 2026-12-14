"""LangChain @tool wrapping Adzuna job search and normalization."""

from __future__ import annotations

import json
import logging
from typing import Any

from langchain_core.tools import tool

from app.services.job_normalizer import normalize_adzuna_results
from app.tools.adzuna_client import AdzunaClient, AdzunaClientError

logger = logging.getLogger(__name__)

_DEFAULT_CLIENT: AdzunaClient | None = None


def set_adzuna_client(client: AdzunaClient | None) -> None:
    """Override the AdzunaClient instance (used for testing/DI)."""
    global _DEFAULT_CLIENT
    _DEFAULT_CLIENT = client


def _get_client() -> AdzunaClient:
    return _DEFAULT_CLIENT or AdzunaClient()


@tool
def search_jobs(
    query: str,
    location: str = "",
    country: str = "in",
    page: int = 1,
    max_days_old: int | None = None,
) -> str:
    """
    Search real job postings using the Adzuna API.
    Args:
        query: Job title or keywords (e.g., "Data Analyst", "Software Engineer").
        location: City, state, or region (e.g., "Bangalore", "Austin, TX").
        country: 2-letter lowercase ISO country code (e.g., "in", "us", "gb").
        page: 1-based results page number (1 to 10).
        max_days_old: Optional maximum age of postings in days.
    Returns:
        JSON string containing normalized job postings with source URLs.
    """
    clean_query = query.strip()
    if not clean_query:
        return json.dumps({"ok": False, "error": "Query must not be empty.", "postings": []})

    bounded_page = max(1, min(int(page), 10))
    clean_country = (country or "in").strip().lower()

    try:
        payload = _get_client().search_jobs(
            query=clean_query,
            location=location.strip(),
            country=clean_country,
            page=bounded_page,
            results_per_page=50,
            max_days_old=max_days_old,
        )
    except (AdzunaClientError, ValueError) as exc:
        logger.warning("search_jobs tool failed: %s", exc)
        return json.dumps({"ok": False, "error": str(exc), "postings": []})

    raw_results = payload.get("results", [])
    normalized = normalize_adzuna_results(raw_results, country=clean_country)
    response: dict[str, Any] = {
        "ok": True,
        "reported_total": payload.get("count", len(raw_results)),
        "fetched": len(normalized),
        "postings": [job.model_dump() for job in normalized],
    }
    return json.dumps(response, ensure_ascii=False)
