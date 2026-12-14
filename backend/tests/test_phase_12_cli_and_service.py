"""Phase 12 tests: ScoutService controller and Typer CLI."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from app.cli.terminal import cli_app
from app.config import Settings
from app.services.scout_service import ScoutService
from app.tools.jobs_search import set_adzuna_client
from tests.test_phase_11_full_graph_and_reports import (
    _FullWorkflowFakeLLM,
    _mock_adzuna_two_jobs,
)

runner = CliRunner()


def test_scout_service_start_and_resume_tracks_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    monkeypatch.setenv("MIN_POSTINGS", "2")
    monkeypatch.setattr("app.config.Settings.model_config", {**Settings.model_config, "env_file": None})

    set_adzuna_client(_mock_adzuna_two_jobs())
    try:
        service = ScoutService(llm=_FullWorkflowFakeLLM())
        paused = service.start_analysis(
            {"role": "Engineer", "location": "Texas"},
            run_id="run-cli-1",
            output_dir=tmp_path,
        )
        assert paused.status == "interrupted"
        assert paused.interrupt_payload is not None
        assert service.get_status("run-cli-1") == paused

        done = service.resume_analysis(
            "run-cli-1",
            {"role": "Software Engineer", "location": "Austin, TX"},
            output_dir=tmp_path,
        )
        assert done.status == "completed"
        assert done.report_paths is not None
        assert Path(done.report_paths[0]).exists()
        assert Path(done.report_paths[1]).exists()
    finally:
        set_adzuna_client(None)


def test_cli_sample_clear_ambiguous_and_show_latest(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test")
    monkeypatch.setenv("MIN_POSTINGS", "2")
    monkeypatch.setattr("app.config.Settings.model_config", {**Settings.model_config, "env_file": None})

    set_adzuna_client(_mock_adzuna_two_jobs())
    monkeypatch.setattr(
        "app.cli.terminal._build_service",
        lambda: ScoutService(llm=_FullWorkflowFakeLLM()),
    )
    try:
        res_clear = runner.invoke(
            cli_app,
            ["--sample", "clear", "--output-dir", str(tmp_path)],
        )
        assert res_clear.exit_code == 0
        assert "Data Analyst" in res_clear.output
        assert (tmp_path / "market_brief.json").exists()

        res_ambig = runner.invoke(
            cli_app,
            ["--sample", "ambiguous", "--output-dir", str(tmp_path)],
            input="Software Engineer\nAustin, TX\n",
        )
        assert res_ambig.exit_code == 0
        assert "Clarification Needed" in res_ambig.output

        res_latest = runner.invoke(
            cli_app,
            ["--show-latest", "--output-dir", str(tmp_path)],
        )
        assert res_latest.exit_code == 0
        assert "Market Scout Brief" in res_latest.output
    finally:
        set_adzuna_client(None)
