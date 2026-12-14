"""Shared pytest fixtures for backend unit tests."""

import pytest

from app.agent.llm import get_llm
from app.config import get_settings


@pytest.fixture(autouse=True)
def _clear_lru_caches():
    """Ensure cached settings and LLM clients do not leak across tests."""
    get_settings.cache_clear()
    get_llm.cache_clear()
    yield
    get_settings.cache_clear()
    get_llm.cache_clear()
