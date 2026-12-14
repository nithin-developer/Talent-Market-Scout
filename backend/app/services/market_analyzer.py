"""Orchestrates demand, compensation, and skills analysis over normalized postings."""

from __future__ import annotations

from typing import Any

from app.schemas.job import JobPosting
from app.services.demand_analyzer import analyze_demand
from app.services.salary_analyzer import analyze_compensation
from app.services.skill_analyzer import analyze_skills


def analyze_market_data(
    postings: list[JobPosting],
    *,
    preferred_currency: str | None = None,
    llm: Any | None = None,
) -> dict[str, Any]:
    """Run demand, compensation, and skills analysis on a list of JobPostings."""
    demand = analyze_demand(postings)
    compensation, salary_notes = analyze_compensation(
        postings, preferred_currency=preferred_currency
    )
    skills = analyze_skills(postings, llm=llm)

    limitations: list[str] = list(salary_notes)
    if len(postings) == 0:
        limitations.append("Zero postings matched the search criteria.")
    elif not compensation["salary_available"]:
        limitations.append("No disclosed salary figures were available in the retrieved postings.")

    evidence_urls = [job.url for job in postings[:10]]
    return {
        "demand_and_volume": demand,
        "compensation": compensation,
        "skills": skills,
        "limitations": limitations,
        "evidence_urls": evidence_urls,
    }
