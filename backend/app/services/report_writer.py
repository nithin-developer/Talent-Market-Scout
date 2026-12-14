"""Validate MarketBrief with Pydantic and write JSON + Markdown reports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.schemas.market_brief import MarketBrief


def _fmt_money(val: float | None, currency: str | None) -> str:
    if val is None:
        return "N/A"
    curr = currency or ""
    return f"{curr} {val:,.0f}".strip()


def render_markdown(brief: MarketBrief) -> str:
    """Render a validated MarketBrief into an executive-ready Markdown document."""
    d = brief.demand_and_volume
    c = brief.compensation
    r = brief.recommendations
    rn = brief.run_notes

    lines: list[str] = [
        f"# Talent Market Brief: {brief.role} — {brief.location}",
        "",
        f"**Run ID:** `{rn.run_id or 'N/A'}`  |  **Generated:** `{rn.timestamp or 'N/A'}`",
        "",
        "## 1. Executive Summary",
        brief.summary,
        "",
        "## 2. Demand & Hiring Volume",
        f"- **Unique Postings Analyzed:** {d.total_postings}",
        f"- **Unique Employers:** {d.unique_employers}",
        f"- **Postings (Last 7 Days):** {d.postings_last_7_days}",
        f"- **Postings (Last 30 Days):** {d.postings_last_30_days}",
        "",
        "### Top Hiring Employers",
    ]
    if d.top_employers:
        lines.append("| Employer | Postings |")
        lines.append("|---|---|")
        for emp in d.top_employers:
            lines.append(f"| {emp.name} | {emp.posting_count} |")
    else:
        lines.append("_No employer names disclosed._")

    lines.extend(["", "## 3. Compensation Analysis"])
    if c.salary_available:
        pct_disclosed = round(c.disclosure_rate * 100, 1)
        lines.extend(
            [
                f"- **Disclosed Postings:** {c.disclosed_count} ({pct_disclosed}%)",
                f"- **Currency / Period:** {c.currency} / {c.period}",
                f"- **Minimum:** {_fmt_money(c.minimum, c.currency)}",
                f"- **25th Percentile (P25):** {_fmt_money(c.p25, c.currency)}",
                f"- **Median:** {_fmt_money(c.median, c.currency)}",
                f"- **75th Percentile (P75):** {_fmt_money(c.p75, c.currency)}",
                f"- **Maximum:** {_fmt_money(c.maximum, c.currency)}",
            ]
        )
    else:
        lines.append("_Salary data was not disclosed in the retrieved postings._")

    lines.extend(["", "## 4. Most Requested Skills"])
    if brief.skills:
        lines.append("| Skill | Postings | Share | Category |")
        lines.append("|---|---|---|---|")
        for sk in brief.skills:
            lines.append(f"| {sk.skill} | {sk.count} | {sk.percentage}% | {sk.category} |")
    else:
        lines.append("_No skills extracted._")

    lines.extend(["", "## 5. Evidence-Backed Insights"])
    if brief.insights:
        for ins in brief.insights:
            lines.append(
                f"- **[{ins.confidence}]** {ins.finding} "
                f"_(Supporting postings: {ins.supporting_postings})_ — {ins.explanation}"
            )
    else:
        lines.append("_No insights generated._")

    lines.extend(
        [
            "",
            "## 6. Hiring Recommendations",
            f"- **Suggested Job Title:** {r.suggested_job_title}",
            (
                f"- **Recommended Salary Band ({r.salary_band.currency}/{r.salary_band.period}):** "
                f"{_fmt_money(r.salary_band.minimum, r.salary_band.currency)} – "
                f"{_fmt_money(r.salary_band.maximum, r.salary_band.currency)} "
                f"(Median: {_fmt_money(r.salary_band.median, r.salary_band.currency)})"
            ),
            f"- **Priority Skills to Lead With:** {', '.join(r.priority_skills) or 'N/A'}",
            "",
            "## 7. Hiring Outlook",
            f"- **Classification:** **{brief.hiring_outlook.classification}**",
            f"- **Reason:** {brief.hiring_outlook.reason}",
            "",
            "## 8. Data Limitations & Run Notes",
            f"- **Postings Analyzed:** {rn.postings_analyzed}",
            f"- **Clarification Questions Asked:** {rn.questions_asked or ['None']}",
            f"- **Clarification Answers Received:** {rn.answers_received or {}}",
        ]
    )

    if rn.assumptions:
        lines.append("- **Assumptions:**")
        for item in rn.assumptions:
            lines.append(f"  - {item}")
    if rn.limitations:
        lines.append("- **Limitations:**")
        for item in rn.limitations:
            lines.append(f"  - {item}")

    lines.append("")
    return "\n".join(lines)


def write_reports(
    brief_data: MarketBrief | dict[str, Any],
    *,
    output_dir: Path | str = "reports",
) -> tuple[Path, Path]:
    """Validate MarketBrief with Pydantic and write market_brief.json and market_brief.md."""
    brief = (
        brief_data
        if isinstance(brief_data, MarketBrief)
        else MarketBrief.model_validate(brief_data)
    )
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    json_path = out / "market_brief.json"
    md_path = out / "market_brief.md"

    json_path.write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(brief), encoding="utf-8")
    return json_path, md_path
