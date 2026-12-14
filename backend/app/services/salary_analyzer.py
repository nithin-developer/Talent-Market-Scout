"""Deterministic salary normalization and NumPy percentile statistics."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from app.schemas.job import JobPosting


def extract_salary_observations(
    postings: list[JobPosting],
    *,
    preferred_currency: str | None = None,
) -> tuple[list[float], str | None, str | None, list[str]]:
    """
    Group disclosed salary midpoints by (currency, period) so incompatible
    units are never combined. Returns (observations, currency, period, notes).
    """
    buckets: dict[tuple[str, str], list[float]] = defaultdict(list)
    for job in postings:
        s_min = job.salary_min if job.salary_min and job.salary_min > 0 else None
        s_max = job.salary_max if job.salary_max and job.salary_max > 0 else None
        if s_min is None and s_max is None:
            continue

        if s_min is not None and s_max is not None:
            midpoint = (s_min + s_max) / 2.0
        else:
            midpoint = s_min if s_min is not None else float(s_max)  # type: ignore[arg-type]

        currency = (job.salary_currency or "UNKNOWN").upper()
        period = (job.salary_period or "year").lower()
        buckets[(currency, period)].append(float(midpoint))

    if not buckets:
        return [], None, None, []

    notes: list[str] = []
    chosen_key: tuple[str, str] | None = None

    if preferred_currency:
        pref = preferred_currency.strip().upper()
        matching = [(k, v) for k, v in buckets.items() if k[0] == pref]
        if matching:
            chosen_key = max(matching, key=lambda kv: len(kv[1]))[0]

    if chosen_key is None:
        chosen_key = max(buckets.items(), key=lambda kv: len(kv[1]))[0]

    excluded = sum(len(v) for k, v in buckets.items() if k != chosen_key)
    if excluded > 0:
        notes.append(
            f"Excluded {excluded} salary record(s) in other currencies/periods "
            f"to keep statistics strictly in {chosen_key[0]}/{chosen_key[1]}."
        )

    return buckets[chosen_key], chosen_key[0], chosen_key[1], notes


def calculate_salary_statistics(
    salaries: list[float],
    *,
    currency: str | None = None,
    period: str | None = None,
    total_postings: int = 0,
) -> dict[str, Any]:
    """Compute min, P25, median, P75, max, and disclosure rate using NumPy."""
    valid = sorted(float(v) for v in salaries if v is not None and v > 0)
    disclosed = len(valid)
    disclosure_rate = round(disclosed / total_postings, 4) if total_postings > 0 else 0.0

    if not valid:
        return {
            "salary_available": False,
            "disclosed_count": 0,
            "disclosure_rate": disclosure_rate,
            "currency": currency,
            "period": period if period in {"year", "month"} else None,
            "minimum": None,
            "p25": None,
            "median": None,
            "p75": None,
            "maximum": None,
        }

    arr = np.array(valid, dtype=float)
    return {
        "salary_available": True,
        "disclosed_count": disclosed,
        "disclosure_rate": disclosure_rate,
        "currency": currency,
        "period": period if period in {"year", "month"} else "year",
        "minimum": round(float(np.min(arr)), 2),
        "p25": round(float(np.percentile(arr, 25)), 2),
        "median": round(float(np.median(arr)), 2),
        "p75": round(float(np.percentile(arr, 75)), 2),
        "maximum": round(float(np.max(arr)), 2),
    }


def analyze_compensation(
    postings: list[JobPosting],
    *,
    preferred_currency: str | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Analyze compensation from normalized postings without mixing currencies/periods."""
    observations, currency, period, notes = extract_salary_observations(
        postings, preferred_currency=preferred_currency
    )
    stats = calculate_salary_statistics(
        observations,
        currency=currency,
        period=period,
        total_postings=len(postings),
    )
    return stats, notes
