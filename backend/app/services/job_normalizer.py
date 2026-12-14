"""Normalize raw job API records into canonical JobPosting models."""

from __future__ import annotations

import html
import re
from datetime import datetime, timezone
from typing import Any

from pydantic import ValidationError

from app.schemas.job import JobPosting

COUNTRY_CURRENCY_MAP: dict[str, str] = {
    "in": "INR",
    "us": "USD",
    "gb": "GBP",
    "uk": "GBP",
    "ca": "CAD",
    "au": "AUD",
    "sg": "SGD",
    "de": "EUR",
    "fr": "EUR",
    "nl": "EUR",
}

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    text = html.unescape(str(value))
    text = _HTML_TAG_RE.sub(" ", text)
    return _WHITESPACE_RE.sub(" ", text).strip()


def _parse_iso_datetime(value: Any) -> str | None:
    if not value or not isinstance(value, str):
        return None
    raw = value.strip()
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    except ValueError:
        return None


def _to_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        num = float(value)
        return num if num > 0 else None
    except (TypeError, ValueError):
        return None


def _normalize_salary(
    salary_min: Any,
    salary_max: Any,
    *,
    country: str,
    currency: str | None = None,
    period: str | None = None,
) -> tuple[float | None, float | None, str | None, str | None]:
    s_min = _to_float(salary_min)
    s_max = _to_float(salary_max)
    if s_min is None and s_max is None:
        return None, None, None, None

    if s_min is not None and s_max is not None and s_min > s_max:
        s_min, s_max = s_max, s_min

    norm_currency = (currency or COUNTRY_CURRENCY_MAP.get(country.lower(), "")).upper() or None
    raw_period = (period or "year").strip().lower()

    # Convert only when period is explicitly monthly or hourly; otherwise keep as-is.
    if raw_period in {"month", "monthly"}:
        s_min = round(s_min * 12, 2) if s_min is not None else None
        s_max = round(s_max * 12, 2) if s_max is not None else None
        norm_period = "year"
    elif raw_period in {"hour", "hourly"}:
        # Standard full-time assumption: 2080 hours/year (40h/wk * 52w).
        s_min = round(s_min * 2080, 2) if s_min is not None else None
        s_max = round(s_max * 2080, 2) if s_max is not None else None
        norm_period = "year"
    elif raw_period in {"year", "yearly", "annual", "annum"}:
        norm_period = "year"
    else:
        norm_period = raw_period

    return s_min, s_max, norm_currency, norm_period


def normalize_adzuna_record(raw: dict[str, Any], *, country: str = "in") -> JobPosting | None:
    """Convert one raw Adzuna result dict into a JobPosting, or None if malformed."""
    if not isinstance(raw, dict):
        return None

    job_id = _clean_text(raw.get("id"))
    title = _clean_text(raw.get("title"))
    url = _clean_text(raw.get("redirect_url") or raw.get("url"))
    if not job_id or not title or not url:
        return None

    company_raw = raw.get("company")
    company = (
        _clean_text(company_raw.get("display_name"))
        if isinstance(company_raw, dict)
        else _clean_text(company_raw)
    ) or None

    location_raw = raw.get("location")
    location = (
        _clean_text(location_raw.get("display_name"))
        if isinstance(location_raw, dict)
        else _clean_text(location_raw)
    ) or None

    description = _clean_text(raw.get("description"))
    s_min, s_max, s_curr, s_period = _normalize_salary(
        raw.get("salary_min"),
        raw.get("salary_max"),
        country=country,
        currency=raw.get("salary_currency"),
        period=raw.get("salary_period"),
    )

    try:
        return JobPosting(
            id=job_id,
            title=title,
            company=company,
            location=location,
            description=description,
            salary_min=s_min,
            salary_max=s_max,
            salary_currency=s_curr,
            salary_period=s_period,
            created_at=_parse_iso_datetime(raw.get("created")),
            source="adzuna",
            url=url,
            contract_type=_clean_text(raw.get("contract_type")) or None,
            contract_time=_clean_text(raw.get("contract_time")) or None,
        )
    except ValidationError:
        return None


def normalize_adzuna_results(
    results: list[dict[str, Any]],
    *,
    country: str = "in",
) -> list[JobPosting]:
    """Normalize a list of raw Adzuna records, dropping malformed entries."""
    normalized: list[JobPosting] = []
    for item in results:
        posting = normalize_adzuna_record(item, country=country)
        if posting is not None:
            normalized.append(posting)
    return normalized
