"""Three-tier job posting deduplication preserving evidence traceability."""

from __future__ import annotations

import re
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from app.schemas.job import JobPosting

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_TRACKING_PARAM_PREFIXES = ("utm_",)
_TRACKING_PARAMS = {"se", "v", "adref", "fbclid", "gclid"}


def _norm_token(value: str | None) -> str:
    if not value:
        return ""
    return _NON_ALNUM_RE.sub(" ", value.lower()).strip()


def canonicalize_url(url: str) -> str:
    """Strip tracking query parameters and normalize scheme/host/trailing slash."""
    parsed = urlparse(url.strip())
    if not parsed.scheme or not parsed.netloc:
        return url.strip().lower()

    kept_params = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if not k.lower().startswith(_TRACKING_PARAM_PREFIXES) and k.lower() not in _TRACKING_PARAMS
    ]
    clean_path = parsed.path.rstrip("/") or "/"
    return urlunparse(
        (
            parsed.scheme.lower(),
            parsed.netloc.lower(),
            clean_path,
            "",
            urlencode(sorted(kept_params)),
            "",
        )
    )


def deduplicate_jobs(postings: list[JobPosting]) -> list[JobPosting]:
    """
    Remove duplicate postings using three conservative keys:
    1. (source, id)
    2. Canonicalized posting URL
    3. Normalized (company, title, location) when all three are present
    """
    seen_source_ids: set[tuple[str, str]] = set()
    seen_urls: set[str] = set()
    seen_triples: set[tuple[str, str, str]] = set()
    unique: list[JobPosting] = []

    for job in postings:
        source_key = (job.source.lower(), job.id.strip())
        if source_key in seen_source_ids:
            continue

        canon_url = canonicalize_url(job.url)
        if canon_url and canon_url in seen_urls:
            continue

        company_tok = _norm_token(job.company)
        title_tok = _norm_token(job.title)
        loc_tok = _norm_token(job.location)
        triple_key = (company_tok, title_tok, loc_tok) if (company_tok and title_tok and loc_tok) else None
        if triple_key is not None and triple_key in seen_triples:
            continue

        seen_source_ids.add(source_key)
        if canon_url:
            seen_urls.add(canon_url)
        if triple_key is not None:
            seen_triples.add(triple_key)
        unique.append(job)

    return unique
