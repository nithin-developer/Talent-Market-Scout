"""HTTPX client for the Adzuna Jobs Search API."""

from __future__ import annotations

import logging
import time
from typing import Any

import httpx
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.config import get_settings

logger = logging.getLogger(__name__)

ADZUNA_BASE_URL = "https://api.adzuna.com/v1/api/jobs"
VALID_ADZUNA_COUNTRIES = {
    "in", "us", "gb", "ca", "au", "sg", "de", "fr", "nl", "nz",
    "za", "br", "mx", "pl", "at", "be", "ch", "es", "it",
}
_US_STATE_CODES = {
    "al", "ak", "az", "ar", "ca", "co", "ct", "de", "fl", "ga", "hi", "id",
    "il", "ia", "ks", "ky", "la", "me", "md", "ma", "mi", "mn", "ms", "mo",
    "mt", "ne", "nv", "nh", "nj", "nm", "ny", "nc", "nd", "oh", "ok", "or",
    "pa", "ri", "sc", "sd", "tn", "tx", "ut", "vt", "va", "wa", "wv", "wi", "wy",
}


class AdzunaClientError(Exception):
    """Base error for Adzuna API failures."""


class AdzunaAuthError(AdzunaClientError):
    """Raised when Adzuna credentials are missing or rejected (401/403)."""


class AdzunaRateLimitError(AdzunaClientError):
    """Raised when Adzuna rate limits requests (429)."""


class _TransientAdzunaError(AdzunaClientError):
    """Internal marker for retryable HTTP/network errors."""


class _TransientRateLimitError(AdzunaRateLimitError):
    """Internal marker for retryable 429 rate limits."""


class AdzunaClient:
    """Thin, reliable Adzuna search client returning raw API payloads."""

    def __init__(
        self,
        app_id: str | None = None,
        app_key: str | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
        timeout: float = 15.0,
    ) -> None:
        cfg = get_settings()
        self.app_id = (app_id if app_id is not None else cfg.adzuna_app_id).strip()
        self.app_key = (app_key if app_key is not None else cfg.adzuna_app_key).strip()
        self._timeout = httpx.Timeout(timeout, connect=5.0)
        self._transport = transport

    def search_jobs(
        self,
        *,
        query: str,
        location: str = "",
        country: str = "in",
        page: int = 1,
        results_per_page: int = 50,
        max_days_old: int | None = None,
    ) -> dict[str, Any]:
        """Fetch one page of raw job postings from Adzuna."""
        if not self.app_id or not self.app_key:
            raise AdzunaAuthError("ADZUNA_APP_ID and ADZUNA_APP_KEY must be configured.")

        country_code = country.strip().lower()
        if country_code in _US_STATE_CODES:
            country_code = "us"
        if country_code not in VALID_ADZUNA_COUNTRIES:
            raise ValueError(f"Unsupported Adzuna country code: {country!r}")
        if page < 1:
            raise ValueError(f"Page must be >= 1, got {page}")

        url = f"{ADZUNA_BASE_URL}/{country_code}/search/{page}"
        params: dict[str, Any] = {
            "app_id": self.app_id,
            "app_key": self.app_key,
            "what": query.strip(),
            "results_per_page": max(1, min(results_per_page, 50)),
            "content-type": "application/json",
        }
        if location.strip():
            params["where"] = location.strip()
        if max_days_old is not None and max_days_old > 0:
            params["max_days_old"] = max_days_old

        return self._request_with_retry(url, params)

    @retry(
        retry=retry_if_exception_type((_TransientAdzunaError, _TransientRateLimitError)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.5, min=0.5, max=4.0),
        reraise=True,
    )
    def _request_with_retry(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        start = time.perf_counter()
        try:
            with httpx.Client(timeout=self._timeout, transport=self._transport) as client:
                response = client.get(url, params=params)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            logger.warning("Adzuna transient network error: %s", exc)
            raise _TransientAdzunaError(f"Network error calling Adzuna: {exc}") from exc

        elapsed_ms = (time.perf_counter() - start) * 1000

        if response.status_code in (401, 403):
            raise AdzunaAuthError(f"Adzuna authentication failed ({response.status_code}).")
        if response.status_code == 429:
            logger.warning("Adzuna rate limited (429) in %.1fms", elapsed_ms)
            raise _TransientRateLimitError("Adzuna rate limit exceeded (429).")
        if response.status_code >= 500:
            logger.warning("Adzuna server error %s in %.1fms", response.status_code, elapsed_ms)
            raise _TransientAdzunaError(f"Adzuna server error ({response.status_code}).")
        if response.status_code >= 400:
            raise AdzunaClientError(
                f"Adzuna request failed ({response.status_code}): {response.text[:200]}"
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise AdzunaClientError("Adzuna returned invalid JSON.") from exc

        if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
            raise AdzunaClientError("Adzuna response missing expected 'results' list.")

        logger.info(
            "Adzuna search ok: fetched=%d reported_total=%s duration_ms=%.1f",
            len(payload["results"]),
            payload.get("count"),
            elapsed_ms,
        )
        return payload
