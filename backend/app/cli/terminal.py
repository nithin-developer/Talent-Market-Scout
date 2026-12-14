"""Typer + Rich interactive terminal interface for the Joveo Talent Market Scout."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from app.agent.state import HiringRequest
from app.services.scout_service import ScoutExecutionResult, ScoutService

cli_app = typer.Typer(add_completion=False, help="Joveo Talent Market Scout CLI")
console = Console()

_SAMPLES: dict[str, HiringRequest] = {
    "clear": {"role": "Data Analyst", "location": "Bangalore", "country": "in"},
    "ambiguous": {"role": "Engineer", "location": "Texas"},
}


def _collect_interactive_request() -> HiringRequest:
    console.print(
        Panel.fit(
            "[bold cyan]TALENT MARKET SCOUT[/bold cyan]\nAI Talent Market Intelligence (NVIDIA NIM + Adzuna)",
            border_style="cyan",
        )
    )
    role = Prompt.ask("Hiring Role").strip()
    location = Prompt.ask("Location").strip()
    country = Prompt.ask("Country (2-letter code, optional)", default="").strip().lower()
    seniority = Prompt.ask("Seniority (optional)", default="").strip()
    work_mode = Prompt.ask("Work Mode (optional, e.g. Remote/Hybrid/Onsite)", default="").strip()
    currency = Prompt.ask("Currency (optional, e.g. INR/USD)", default="").strip().upper()

    req: HiringRequest = {"role": role, "location": location}
    if country:
        req["country"] = country
    if seniority:
        req["seniority"] = seniority
    if work_mode:
        req["work_mode"] = work_mode
    if currency:
        req["currency"] = currency
    return req


def _collect_clarification_answers(payload: dict) -> dict[str, str]:
    questions: list[str] = payload.get("questions", [])
    missing: list[str] = payload.get("missing_information", [])

    console.print("\n[bold yellow]Clarification Needed[/bold yellow]")
    answers: dict[str, str] = {}
    for idx, question in enumerate(questions, start=1):
        ans = Prompt.ask(f"{idx}. {question}").strip()
        if ans:
            key = missing[idx - 1] if idx - 1 < len(missing) else f"answer_{idx}"
            # Map common discipline/role or location answers directly into request fields too
            lowered_key = key.lower()
            if "role" in lowered_key or "discipline" in lowered_key or "title" in lowered_key:
                answers["role"] = ans
            elif "location" in lowered_key or "city" in lowered_key or "region" in lowered_key:
                answers["location"] = ans
            elif "country" in lowered_key:
                answers["country"] = ans.lower()
            else:
                answers[key] = ans
    return answers


def _render_result(result: ScoutExecutionResult) -> None:
    if result.status == "failed" or not result.market_brief:
        console.print(
            Panel(
                "\n".join(result.errors) or "Analysis failed.",
                title="[bold red]Run Failed[/bold red]",
                border_style="red",
            )
        )
        raise typer.Exit(code=1)

    brief = result.market_brief
    demand = brief.get("demand_and_volume", {})
    comp = brief.get("compensation", {})
    skills = brief.get("skills", [])
    recs = brief.get("recommendations", {})
    outlook = brief.get("hiring_outlook", {})

    console.print(
        Panel.fit(
            f"[bold green]{brief.get('role')} — {brief.get('location')}[/bold green]\n"
            f"Run ID: {result.run_id}\n"
            f"{brief.get('summary', '')}",
            title="Market Scout Brief",
            border_style="green",
        )
    )

    metrics = Table(show_header=True, header_style="bold cyan")
    metrics.add_column("Metric")
    metrics.add_column("Value")
    metrics.add_row("Unique Postings", str(demand.get("total_postings", 0)))
    metrics.add_row("Unique Employers", str(demand.get("unique_employers", 0)))
    if comp.get("salary_available"):
        curr = comp.get("currency", "")
        metrics.add_row(
            f"Median Salary ({curr}/{comp.get('period', 'year')})",
            f"{comp.get('median'):,.0f}" if comp.get("median") else "N/A",
        )
        metrics.add_row(
            "Middle 50% (P25–P75)",
            f"{comp.get('p25'):,.0f} – {comp.get('p75'):,.0f}",
        )
    else:
        metrics.add_row("Salary Data", "Not disclosed in retrieved postings")
    metrics.add_row("Top Skills", ", ".join(s["skill"] for s in skills[:5]) or "N/A")
    metrics.add_row("Suggested Title", str(recs.get("suggested_job_title", "N/A")))
    metrics.add_row(
        "Hiring Outlook",
        f"{outlook.get('classification', 'N/A')} — {outlook.get('reason', '')}",
    )
    console.print(metrics)

    if result.report_paths:
        console.print("\n[bold]Reports generated:[/bold]")
        for p in result.report_paths:
            console.print(f"  • {p}")


def run_cli(
    sample: Optional[str] = typer.Option(
        None,
        "--sample",
        help="Run a built-in sample: 'clear' or 'ambiguous'.",
    ),
    show_latest: bool = typer.Option(
        False,
        "--show-latest",
        help="Display the latest generated reports/market_brief.json.",
    ),
    output_dir: Path = typer.Option(
        Path("reports"),
        "--output-dir",
        help="Directory where JSON and Markdown reports are written.",
    ),
) -> None:
    """Run the Joveo Talent Market Scout interactive CLI."""
    if show_latest:
        latest = output_dir / "market_brief.json"
        if not latest.exists():
            console.print(f"[red]No report found at {latest}[/red]")
            raise typer.Exit(code=1)
        data = json.loads(latest.read_text(encoding="utf-8"))
        _render_result(
            ScoutExecutionResult(
                run_id=data.get("run_notes", {}).get("run_id", "latest"),
                status="completed",
                market_brief=data,
                report_paths=(str(latest), str(output_dir / "market_brief.md")),
            )
        )
        return

    if sample is not None:
        key = sample.strip().lower()
        if key not in _SAMPLES:
            console.print(f"[red]Unknown sample {sample!r}. Choose 'clear' or 'ambiguous'.[/red]")
            raise typer.Exit(code=2)
        request = dict(_SAMPLES[key])
    else:
        request = _collect_interactive_request()

    console.print("\n[cyan]Starting analysis...[/cyan]")
    service = _build_service()
    result = service.start_analysis(request, output_dir=output_dir)

    while result.status == "interrupted" and result.interrupt_payload:
        answers = _collect_clarification_answers(result.interrupt_payload)
        result = service.resume_analysis(result.run_id, answers, output_dir=output_dir)

    _render_result(result)


def _build_service() -> ScoutService:
    """Factory function (easy to monkeypatch in CLI tests)."""
    return ScoutService()


cli_app.command()(run_cli)
