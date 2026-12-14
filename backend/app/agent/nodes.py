"""LangGraph node implementations for the Talent Market Scout workflow."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.types import interrupt
from pydantic import BaseModel, Field

from app.agent.llm import get_llm, invoke_structured
from app.agent.prompts import (
    CLARITY_SYSTEM_PROMPT,
    CLARITY_USER_TEMPLATE,
    MARKET_BRIEF_SYSTEM_PROMPT,
    SEARCH_AGENT_SYSTEM_PROMPT,
    SEARCH_PLAN_SYSTEM_PROMPT,
)
from app.agent.state import AgentState, HiringRequest
from app.config import get_settings
from app.schemas.job import JobPosting
from app.schemas.market_brief import (
    HiringOutlook,
    Insight,
    MarketBrief,
    Recommendations,
    RunNotes,
    SalaryBand,
)
from app.services.batch_analyzer import analyze_in_batches
from app.services.deduplicator import deduplicate_jobs
from app.services.market_analyzer import analyze_market_data
from app.tools.jobs_search import search_jobs

logger = logging.getLogger(__name__)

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


def _sanitize_country(code: str | None) -> str | None:
    if not code:
        return None
    c = code.strip().lower()
    if c in VALID_ADZUNA_COUNTRIES:
        return c
    if c in _US_STATE_CODES:
        return "us"
    return None


class ClarityAssessment(BaseModel):
    """Structured output for request clarity evaluation."""

    is_clear: bool
    missing_information: list[str] = Field(default_factory=list)
    questions: list[str] = Field(default_factory=list)
    normalized_country: str | None = None


def validate_request(state: AgentState) -> dict[str, Any]:
    """Normalize incoming request fields and record initial audit note."""
    raw_req = state.get("request") or {}
    cleaned: HiringRequest = {}
    for key, val in raw_req.items():
        if isinstance(val, str):
            stripped = val.strip()
            if stripped:
                cleaned[key] = stripped  # type: ignore[literal-required]
        elif val is not None:
            cleaned[key] = val  # type: ignore[literal-required]

    if "country" in cleaned and isinstance(cleaned["country"], str):
        sanitized = _sanitize_country(cleaned["country"])
        if sanitized:
            cleaned["country"] = sanitized
        else:
            cleaned.pop("country", None)

    notes = list(state.get("run_notes", []))
    notes.append(f"Validated hiring request for role={cleaned.get('role', '<missing>')!r}.")
    return {
        "request": cleaned,
        "run_notes": notes,
    }


def _heuristic_clarity_fallback(request: HiringRequest) -> ClarityAssessment:
    """Deterministic safety net if the LLM fails to return valid structured clarity."""
    missing: list[str] = []
    questions: list[str] = []

    role = (request.get("role") or "").strip()
    location = (request.get("location") or "").strip()

    if not role:
        missing.append("role")
        questions.append("What specific job role or title are you hiring for?")
    if not location:
        missing.append("location")
        questions.append("Which city, state, or region should we search?")

    return ClarityAssessment(
        is_clear=len(missing) == 0,
        missing_information=missing,
        questions=questions[:3],
    )


def assess_clarity(state: AgentState, *, llm: Any | None = None) -> dict[str, Any]:
    """Evaluate whether the hiring request is specific enough to search."""
    request: HiringRequest = dict(state.get("request") or {})
    answers = state.get("clarification_answers") or {}
    notes = list(state.get("run_notes", []))
    errors = list(state.get("errors", []))

    # Fast-fail to clarification if core fields are completely empty.
    if not request.get("role") or not request.get("location"):
        fallback = _heuristic_clarity_fallback(request)
        notes.append("Request missing core role or location; clarification required.")
        return {
            "is_clear": False,
            "missing_information": fallback.missing_information,
            "clarification_questions": fallback.questions[:3],
            "run_notes": notes,
        }

    client = llm or get_llm()
    messages = [
        ("system", CLARITY_SYSTEM_PROMPT),
        (
            "human",
            CLARITY_USER_TEMPLATE.format(
                request_json=json.dumps(request, ensure_ascii=False),
                answers_json=json.dumps(answers, ensure_ascii=False),
            ),
        ),
    ]

    assessment: ClarityAssessment | None = None
    try:
        structured_llm = client.with_structured_output(ClarityAssessment)
        result = structured_llm.invoke(messages)
        if isinstance(result, ClarityAssessment):
            assessment = result
        elif isinstance(result, dict):
            assessment = ClarityAssessment.model_validate(result)
    except Exception as exc:
        logger.warning("Structured clarity assessment failed, using fallback: %s", exc)
        errors.append(f"Clarity LLM structured output error: {exc}")

    if assessment is None:
        assessment = _heuristic_clarity_fallback(request)

    if assessment.normalized_country and not request.get("country"):
        sanitized = _sanitize_country(assessment.normalized_country)
        if sanitized:
            request["country"] = sanitized

    filtered_missing = [
        m for m in assessment.missing_information
        if m.strip() and "normalized_country" not in m.lower()
    ]
    questions = (
        []
        if assessment.is_clear
        else [
            q.strip()
            for q in assessment.questions
            if q.strip() and "normalized_country" not in q.lower()
        ][:3]
    )
    is_clear = assessment.is_clear or len(questions) == 0

    notes.append(
        "Request assessed as clear."
        if is_clear
        else f"Request ambiguous ({len(questions)} clarification question(s) generated)."
    )

    return {
        "request": request,
        "is_clear": is_clear,
        "missing_information": [] if is_clear else filtered_missing,
        "clarification_questions": questions,
        "run_notes": notes,
        "errors": errors,
    }


_REQUEST_FIELDS = {
    "role",
    "location",
    "country",
    "seniority",
    "work_mode",
    "currency",
    "employment_type",
}


def clarify_request(state: AgentState) -> dict[str, Any]:
    """Pause execution via LangGraph interrupt() to collect human clarification."""
    questions = state.get("clarification_questions", [])
    original_request = dict(state.get("request") or {})

    raw_answers = interrupt(
        {
            "type": "clarification",
            "questions": questions,
            "missing_information": state.get("missing_information", []),
            "original_request": original_request,
        }
    )

    answers: dict[str, str] = {}
    if isinstance(raw_answers, dict):
        answers = {
            str(k).strip(): str(v).strip()
            for k, v in raw_answers.items()
            if str(v).strip()
        }
    elif isinstance(raw_answers, str) and raw_answers.strip():
        answers = {"response": raw_answers.strip()}

    updated_request: HiringRequest = dict(original_request)
    for field in _REQUEST_FIELDS:
        if field in answers and answers[field]:
            if field == "country":
                val = _sanitize_country(answers[field])
                if val:
                    updated_request["country"] = val
            else:
                updated_request[field] = answers[field]  # type: ignore[literal-required]

    merged_answers = {**(state.get("clarification_answers") or {}), **answers}
    notes = list(state.get("run_notes", []))
    notes.append(f"Human clarification received: {answers}")

    return {
        "request": updated_request,
        "clarification_answers": merged_answers,
        "status": "running",
        "run_notes": notes,
    }


class SearchPlan(BaseModel):
    """Structured search plan for the Adzuna jobs tool."""

    primary_query: str
    title_variants: list[str] = Field(default_factory=list)
    location: str = ""
    country: str = "in"
    max_days_old: int = 30
    target_postings: int = 100


def plan_search(state: AgentState, *, llm: Any | None = None) -> dict[str, Any]:
    """Draft a structured search plan from the clarified hiring request."""
    req = state.get("request") or {}
    cfg = get_settings()
    notes = list(state.get("run_notes", []))
    errors = list(state.get("errors", []))

    fallback = SearchPlan(
        primary_query=req.get("role", ""),
        title_variants=[],
        location=req.get("location", ""),
        country=(req.get("country") or "in").lower(),
        max_days_old=30,
        target_postings=cfg.target_postings,
    )

    plan: SearchPlan | None = None
    client = llm or get_llm()
    try:
        structured = client.with_structured_output(SearchPlan)
        result = structured.invoke(
            [
                ("system", SEARCH_PLAN_SYSTEM_PROMPT),
                ("human", f"Hiring request:\n{json.dumps(req, ensure_ascii=False)}"),
            ]
        )
        if isinstance(result, SearchPlan):
            plan = result
        elif isinstance(result, dict):
            plan = SearchPlan.model_validate(result)
    except Exception as exc:
        logger.warning("Search planning LLM failed, using deterministic fallback: %s", exc)
        errors.append(f"Search plan LLM error: {exc}")

    if plan is None or not plan.primary_query.strip():
        plan = fallback

    plan_dict = plan.model_dump()
    plan_dict["country"] = (plan_dict.get("country") or req.get("country") or "in").strip().lower()
    notes.append(
        f"Search plan created: query={plan_dict['primary_query']!r}, "
        f"location={plan_dict['location']!r}, country={plan_dict['country']!r}."
    )
    return {
        "search_plan": plan_dict,
        "run_notes": notes,
        "errors": errors,
    }


def _compact_tool_message(msg: ToolMessage) -> ToolMessage:
    """Strip bulky posting arrays before sending ToolMessage back to the LLM."""
    raw = msg.content if isinstance(msg.content, str) else json.dumps(msg.content)
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            summary = {
                "ok": data.get("ok"),
                "fetched": data.get("fetched", len(data.get("postings", []))),
                "reported_total": data.get("reported_total"),
                "error": data.get("error"),
            }
            return ToolMessage(content=json.dumps(summary), tool_call_id=msg.tool_call_id)
    except ValueError:
        pass
    return ToolMessage(content=str(raw)[:500], tool_call_id=msg.tool_call_id)


def search_agent(state: AgentState, *, llm: Any | None = None) -> dict[str, Any]:
    """Invoke ChatNVIDIA bound to search_jobs so the model directs tool calls."""
    raw_llm = llm or get_llm()
    plan = state.get("search_plan") or {}
    attempt = state.get("search_attempt", 0)
    history = list(state.get("messages", []))

    # Only keep the current attempt's trailing AI/Tool messages, with ToolMessages compacted.
    recent_tail: list[Any] = []
    if history and isinstance(history[-1], ToolMessage):
        for msg in reversed(history):
            if isinstance(msg, HumanMessage):
                break
            recent_tail.append(_compact_tool_message(msg) if isinstance(msg, ToolMessage) else msg)
        recent_tail.reverse()

    tool_calls_this_attempt = sum(1 for m in recent_tail if isinstance(m, ToolMessage))

    # Cap at 2 tool-call rounds per search attempt to prevent runaway loops/context growth.
    if tool_calls_this_attempt >= 2:
        from langchain_core.messages import AIMessage

        return {"messages": [AIMessage(content="Completed search tool calls for this attempt.")]}

    client = raw_llm.bind_tools([search_jobs])
    if not recent_tail:
        prompt_text = (
            f"Search attempt #{attempt + 1}.\n"
            f"Search plan: {json.dumps(plan, ensure_ascii=False)}\n"
            f"Existing unique postings collected so far: {len(state.get('jobs', []))}.\n"
            "Call `search_jobs` to retrieve real postings for this search plan."
        )
        invoke_messages = [
            SystemMessage(content=SEARCH_AGENT_SYSTEM_PROMPT),
            HumanMessage(content=prompt_text),
        ]
    else:
        invoke_messages = [SystemMessage(content=SEARCH_AGENT_SYSTEM_PROMPT), *recent_tail]

    ai_msg = client.invoke(invoke_messages)
    return {"messages": [ai_msg]}


def collect_and_dedupe(state: AgentState) -> dict[str, Any]:
    """Parse ToolMessage payloads from search_jobs, validate, and deduplicate."""
    existing_jobs = [JobPosting.model_validate(j) for j in state.get("jobs", [])]
    collected: list[JobPosting] = list(existing_jobs)
    errors = list(state.get("errors", []))
    notes = list(state.get("run_notes", []))

    new_count = 0
    for msg in state.get("messages", []):
        if not isinstance(msg, ToolMessage):
            continue
        content = msg.content if isinstance(msg.content, str) else json.dumps(msg.content)
        try:
            payload = json.loads(content)
        except ValueError:
            continue
        if not isinstance(payload, dict):
            continue
        if payload.get("ok") is False and payload.get("error"):
            err_msg = f"Jobs API error: {payload['error']}"
            if err_msg not in errors:
                errors.append(err_msg)
            continue
        for raw_job in payload.get("postings", []):
            try:
                collected.append(JobPosting.model_validate(raw_job))
                new_count += 1
            except Exception:
                continue

    deduped = deduplicate_jobs(collected)
    notes.append(
        f"Collected {new_count} postings from tool output; "
        f"total unique postings: {len(deduped)}."
    )
    return {
        "jobs": [j.model_dump() for j in deduped],
        "run_notes": notes,
        "errors": errors,
    }


def evaluate_postings(state: AgentState) -> dict[str, Any]:
    """Check whether collected unique postings meet the minimum evidence threshold."""
    cfg = get_settings()
    count = len(state.get("jobs", []))
    is_sufficient = count >= cfg.min_postings
    notes = list(state.get("run_notes", []))

    if is_sufficient:
        notes.append(f"Posting count ({count}) meets minimum threshold ({cfg.min_postings}).")
    else:
        notes.append(
            f"Posting count ({count}) is below minimum threshold ({cfg.min_postings}); "
            f"retry {state.get('search_attempt', 0)}/{cfg.max_search_retries}."
        )

    return {
        "is_sufficient": is_sufficient,
        "limited_evidence": not is_sufficient,
        "run_notes": notes,
    }


_SENIORITY_PREFIXES = ("senior ", "sr. ", "sr ", "lead ", "principal ", "staff ", "junior ", "jr ")


def broaden_search(state: AgentState) -> dict[str, Any]:
    """Broaden query, recency window, or location for a retry attempt."""
    attempt = state.get("search_attempt", 0) + 1
    plan = dict(state.get("search_plan") or {})
    notes = list(state.get("run_notes", []))

    primary = str(plan.get("primary_query", "")).strip()
    variants = [str(v).strip() for v in plan.get("title_variants", []) if str(v).strip()]

    if attempt == 1:
        # First retry: use next title variant or strip seniority prefix, and widen to 60 days.
        if variants:
            next_query = variants.pop(0)
            plan["primary_query"] = next_query
            plan["title_variants"] = variants
        else:
            lowered = primary.lower()
            for prefix in _SENIORITY_PREFIXES:
                if lowered.startswith(prefix):
                    plan["primary_query"] = primary[len(prefix) :].strip()
                    break
        plan["max_days_old"] = max(int(plan.get("max_days_old", 30)), 60)
    else:
        # Second retry: widen location to region/country-wide and max_days_old=90.
        loc = str(plan.get("location", "")).strip()
        if "," in loc:
            plan["location"] = loc.split(",", 1)[1].strip()
        else:
            plan["location"] = ""
        plan["max_days_old"] = max(int(plan.get("max_days_old", 60)), 90)

    notes.append(
        f"Broadening search (retry {attempt}): query={plan.get('primary_query')!r}, "
        f"location={plan.get('location')!r}, max_days_old={plan.get('max_days_old')}."
    )
    return {
        "search_attempt": attempt,
        "search_plan": plan,
        "run_notes": notes,
    }


def fail_run(state: AgentState) -> dict[str, Any]:
    """Controlled terminal failure when the jobs API fails completely."""
    notes = list(state.get("run_notes", []))
    notes.append("Run terminated with controlled error: jobs API failed and 0 postings were retrieved.")
    return {
        "status": "failed",
        "completed_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "run_notes": notes,
    }


def analyze_market(state: AgentState, *, llm: Any | None = None) -> dict[str, Any]:
    """Run deterministic + LLM market analysis (batched when >200 postings)."""
    cfg = get_settings()
    req = state.get("request") or {}
    postings = [JobPosting.model_validate(j) for j in state.get("jobs", [])]
    preferred_currency = req.get("currency")
    notes = list(state.get("run_notes", []))

    if len(postings) > cfg.max_analysis_batch_size:
        analysis = analyze_in_batches(
            postings,
            preferred_currency=preferred_currency,
            batch_size=cfg.max_analysis_batch_size,
            llm=llm,
        )
        notes.append(
            f"Completed batched analysis across {analysis.get('batch_count', 1)} batches "
            f"({len(postings)} postings)."
        )
    else:
        analysis = analyze_market_data(
            postings,
            preferred_currency=preferred_currency,
            llm=llm,
        )
        notes.append(f"Completed market analysis for {len(postings)} postings.")

    return {
        "analysis": analysis,
        "run_notes": notes,
    }


class BriefNarrative(BaseModel):
    """Structured LLM synthesis grounded on computed market statistics."""

    summary: str = Field(min_length=1)
    insights: list[Insight] = Field(default_factory=list)
    suggested_job_title: str = Field(min_length=1)
    hiring_outlook: HiringOutlook
    assumptions: list[str] = Field(default_factory=list)


def _fallback_brief_narrative(
    role: str,
    location: str,
    analysis: dict[str, Any],
    limited_evidence: bool,
) -> BriefNarrative:
    demand = analysis.get("demand_and_volume", {})
    total = demand.get("total_postings", 0)
    employers = demand.get("unique_employers", 0)
    skills = analysis.get("skills", [])
    top_skill_names = [s["skill"] for s in skills[:3]]

    confidence = "High" if total >= 30 else ("Medium" if total >= 10 else "Low")
    outlook_cls = "Competitive" if employers >= 15 else ("Hard to fill" if total < 10 else "Favourable")

    caveat = " (limited sample)" if limited_evidence else ""
    summary = (
        f"Analyzed {total} unique {role} postings in {location} across {employers} employers{caveat}. "
        f"Top requested skills include {', '.join(top_skill_names) if top_skill_names else 'general domain skills'}."
    )
    insights = [
        Insight(
            finding=f"{total} unique postings found across {employers} employers.",
            confidence=confidence,  # type: ignore[arg-type]
            supporting_postings=total,
            explanation="Derived directly from deduplicated job board records.",
        )
    ]
    if skills:
        top = skills[0]
        insights.append(
            Insight(
                finding=f"{top['skill']} is the most requested skill ({top['percentage']}% of postings).",
                confidence=confidence,  # type: ignore[arg-type]
                supporting_postings=top["count"],
                explanation=f"Explicitly mentioned in {top['count']} of {total} postings.",
            )
        )

    return BriefNarrative(
        summary=summary,
        insights=insights,
        suggested_job_title=role,
        hiring_outlook=HiringOutlook(
            classification=outlook_cls,  # type: ignore[arg-type]
            reason=f"Based on {total} postings across {employers} employers.",
        ),
        assumptions=["Salary figures reflect employer-disclosed ranges normalized to annual terms where applicable."],
    )


def generate_brief(state: AgentState, *, llm: Any | None = None) -> dict[str, Any]:
    """Generate and validate the final MarketBrief Pydantic object."""
    req = state.get("request") or {}
    role = req.get("role", "Unknown Role")
    location = req.get("location", "Unknown Location")
    analysis = state.get("analysis") or {}
    limited_evidence = bool(state.get("limited_evidence", False))
    notes = list(state.get("run_notes", []))
    errors = list(state.get("errors", []))

    client = llm or get_llm()
    narrative: BriefNarrative | None = None
    prompt_payload = {
        "role": role,
        "location": location,
        "limited_evidence": limited_evidence,
        "demand_and_volume": analysis.get("demand_and_volume", {}),
        "compensation": analysis.get("compensation", {}),
        "skills": analysis.get("skills", [])[:10],
        "limitations": analysis.get("limitations", []),
    }

    for attempt in range(2):
        try:
            narrative = invoke_structured(
                client,
                BriefNarrative,
                [
                    ("system", MARKET_BRIEF_SYSTEM_PROMPT),
                    ("human", json.dumps(prompt_payload, ensure_ascii=False)),
                ],
            )
            break
        except Exception as exc:
            logger.warning("Brief narrative attempt %d failed: %s", attempt + 1, exc)
            if attempt == 1:
                errors.append(f"Brief narrative LLM error: {exc}")

    if narrative is None:
        narrative = _fallback_brief_narrative(role, location, analysis, limited_evidence)

    comp = analysis.get("compensation", {})
    band_currency = comp.get("currency") or req.get("currency") or "USD"
    band_period = comp.get("period") if comp.get("period") in {"year", "month"} else "year"
    salary_band = SalaryBand(
        currency=band_currency,
        period=band_period,
        minimum=comp.get("p25") or comp.get("minimum"),
        median=comp.get("median"),
        maximum=comp.get("p75") or comp.get("maximum"),
    )

    limitations = list(analysis.get("limitations", []))
    if limited_evidence:
        limitations.append(
            f"Limited evidence: only {len(state.get('jobs', []))} unique postings retrieved "
            f"(below MIN_POSTINGS={get_settings().min_postings})."
        )

    completed_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    brief = MarketBrief(
        role=role,
        location=location,
        summary=narrative.summary,
        demand_and_volume=analysis.get("demand_and_volume", {}),
        compensation=comp,
        skills=analysis.get("skills", []),
        insights=narrative.insights,
        recommendations=Recommendations(
            suggested_job_title=narrative.suggested_job_title,
            salary_band=salary_band,
            priority_skills=[s["skill"] for s in analysis.get("skills", [])[:5]],
        ),
        hiring_outlook=narrative.hiring_outlook,
        run_notes=RunNotes(
            run_id=state.get("run_id", ""),
            timestamp=completed_at,
            questions_asked=state.get("clarification_questions", []),
            answers_received=state.get("clarification_answers", {}),
            postings_analyzed=len(state.get("jobs", [])),
            assumptions=narrative.assumptions,
            limitations=limitations,
        ),
    )

    notes.append("Validated MarketBrief Pydantic output.")
    return {
        "market_brief": brief.model_dump(),
        "completed_at": completed_at,
        "status": "completed",
        "run_notes": notes,
        "errors": errors,
    }
