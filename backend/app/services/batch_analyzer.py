"""Batch market analysis for >200 postings without averaging batch statistics."""

from __future__ import annotations

from typing import Any

from app.config import get_settings
from app.schemas.job import JobPosting
from app.services.demand_analyzer import analyze_demand
from app.services.salary_analyzer import analyze_compensation
from app.services.skill_analyzer import aggregate_skill_counts, extract_posting_skill_sets


def analyze_in_batches(
    postings: list[JobPosting],
    *,
    preferred_currency: str | None = None,
    batch_size: int | None = None,
    llm: Any | None = None,
) -> dict[str, Any]:
    """
    Process postings in batches of at most `batch_size` (default 200) for LLM
    skill extraction, then merge raw observations for exact Python statistics.
    """
    size = batch_size or get_settings().max_analysis_batch_size
    if size < 1:
        raise ValueError(f"batch_size must be >= 1, got {size}")

    batches = [postings[i : i + size] for i in range(0, len(postings), size)] or [[]]
    batch_sizes = [len(b) for b in batches if b]

    all_skill_sets: list[tuple[set[str], set[str]]] = []
    for batch in batches:
        if not batch:
            continue
        all_skill_sets.extend(extract_posting_skill_sets(batch, llm=llm))

    demand = analyze_demand(postings)
    compensation, salary_notes = analyze_compensation(
        postings, preferred_currency=preferred_currency
    )
    skills = aggregate_skill_counts(all_skill_sets, len(postings))

    limitations: list[str] = list(salary_notes)
    if len(postings) == 0:
        limitations.append("Zero postings matched the search criteria.")
    elif not compensation["salary_available"]:
        limitations.append("No disclosed salary figures were available in the retrieved postings.")

    return {
        "demand_and_volume": demand,
        "compensation": compensation,
        "skills": skills,
        "limitations": limitations,
        "evidence_urls": [job.url for job in postings[:10]],
        "batch_count": len(batch_sizes),
        "batch_sizes": batch_sizes,
    }
