"""Deterministic hiring demand and employer volume analysis."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone
from typing import Any

from app.schemas.job import JobPosting


def _parse_utc(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def analyze_demand(
    postings: list[JobPosting],
    *,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Compute posting volume, recency counts, and top hiring employers."""
    ref_now = now or datetime.now(timezone.utc)
    cutoff_7d = ref_now - timedelta(days=7)
    cutoff_30d = ref_now - timedelta(days=30)

    employer_counts: Counter[str] = Counter()
    last_7_days = 0
    last_30_days = 0

    for job in postings:
        if job.company and job.company.strip():
            employer_counts[job.company.strip()] += 1

        created = _parse_utc(job.created_at)
        if created is not None:
            if created >= cutoff_7d:
                last_7_days += 1
            if created >= cutoff_30d:
                last_30_days += 1

    top_employers = [
        {"name": name, "posting_count": count}
        for name, count in sorted(employer_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
    ]

    return {
        "total_postings": len(postings),
        "unique_employers": len(employer_counts),
        "postings_last_7_days": last_7_days,
        "postings_last_30_days": last_30_days,
        "top_employers": top_employers,
    }
