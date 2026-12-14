"""Phase 1 tests: configuration loading and ChatNVIDIA factory."""

import pytest
from pydantic import ValidationError

from app.agent.llm import get_llm
from app.config import Settings, get_settings


def test_settings_requires_nvidia_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_settings_loads_defaults_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test-key-123")
    monkeypatch.delenv("NVIDIA_MODEL", raising=False)
    cfg = Settings(_env_file=None)

    assert cfg.nvidia_api_key == "nvapi-test-key-123"
    assert cfg.nvidia_model == "nvidia/nemotron-3.5-super-vl-120b-a12b"
    assert cfg.nvidia_base_url == "https://integrate.api.nvidia.com/v1"
    assert cfg.min_postings == 30
    assert cfg.target_postings == 100
    assert cfg.max_search_retries == 2
    assert cfg.max_analysis_batch_size == 200


def test_get_llm_returns_cached_chat_nvidia(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test-key-123")
    monkeypatch.setattr("app.config.Settings.model_config", {**Settings.model_config, "env_file": None})
    get_settings.cache_clear()

    llm1 = get_llm()
    llm2 = get_llm()

    assert llm1 is llm2
    assert llm1.model == "nvidia/nemotron-3.5-super-vl-120b-a12b"
    assert llm1.temperature == 0
    assert llm1.max_tokens == 4096
