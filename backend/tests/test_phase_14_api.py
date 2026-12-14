"""Phase 14 tests: FastAPI REST endpoints and country/clarification sanitization."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.agent.nodes import ClarityAssessment, _sanitize_country, assess_clarity
from app.agent.state import create_initial_state
from app.api.routes import get_scout_service
from app.api.server import app
from app.config import Settings
from app.services.scout_service import ScoutService
from app.tools.jobs_search import set_adzuna_client
from tests.test_phase_11_full_graph_and_reports import (
    _FullWorkflowFakeLLM,
    _mock_adzuna_two_jobs,
)


def test_sanitize_country_maps_us_states_and_filters_normalized_country_question() -> None:
    assert _sanitize_country("TX") == "us"
    assert _sanitize_country("in") == "in"
    assert _sanitize_country("ZZ") is None

    class _LeakyClarityLLM:
        def with_structured_output(self, _schema):
            return self

        def invoke(self, _msgs):
            return ClarityAssessment(
                is_clear=False,
                missing_information=["engineering_discipline", "normalized_country"],
                questions=["Which engineering discipline?", "normalized_country: TX"],
                normalized_country="tx",
            )

    state = create_initial_state({"role": "Software", "location": "Texas"})
    out = assess_clarity(state, llm=_LeakyClarityLLM())
    assert out["request"]["country"] == "us"
    assert out["missing_information"] == ["engineering_discipline"]
    assert out["clarification_questions"] == ["Which engineering discipline?"]


def test_fastapi_endpoints_full_flow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    monkeypatch.setenv("MIN_POSTINGS", "2")
    monkeypatch.setattr("app.config.Settings.model_config", {**Settings.model_config, "env_file": None})
    monkeypatch.chdir(tmp_path)

    set_adzuna_client(_mock_adzuna_two_jobs())
    service = ScoutService(llm=_FullWorkflowFakeLLM())
    app.dependency_overrides[get_scout_service] = lambda: service

    try:
        client = TestClient(app)

        health = client.get("/api/v1/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        # 1. Start ambiguous analysis -> interrupted
        started = client.post(
            "/api/v1/analysis",
            json={"role": "Engineer", "location": "Texas"},
        )
        assert started.status_code == 200
        data = started.json()
        run_id = data["run_id"]
        assert data["status"] == "interrupted"
        assert len(data["interrupt_payload"]["questions"]) == 2

        # Report before completion returns 409
        premature = client.get(f"/api/v1/analysis/{run_id}/report")
        assert premature.status_code == 409

        # 2. Resume -> completed
        resumed = client.post(
            f"/api/v1/analysis/{run_id}/resume",
            json={"answers": {"role": "Software Engineer", "location": "Austin, TX"}},
        )
        assert resumed.status_code == 200
        assert resumed.json()["status"] == "completed"

        # 3. Status & Report endpoints
        status_res = client.get(f"/api/v1/analysis/{run_id}/status")
        assert status_res.status_code == 200
        assert status_res.json()["status"] == "completed"

        report_res = client.get(f"/api/v1/analysis/{run_id}/report")
        assert report_res.status_code == 200
        assert report_res.json()["demand_and_volume"]["total_postings"] == 2

        # 4. Unknown run_id -> 404
        missing = client.get("/api/v1/analysis/nonexistent/status")
        assert missing.status_code == 404
    finally:
        app.dependency_overrides.clear()
        set_adzuna_client(None)
