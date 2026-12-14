"""LLM-assisted skill extraction with alias canonicalization and text grounding."""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from pydantic import BaseModel, Field

from app.agent.llm import get_llm, invoke_structured
from app.agent.prompts import SKILL_EXTRACTION_SYSTEM_PROMPT
from app.schemas.job import JobPosting

logger = logging.getLogger(__name__)

SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "psql": "PostgreSQL",
    "mysql": "MySQL",
    "mssql": "SQL Server",
    "sql server": "SQL Server",
    "sql": "SQL",
    "python": "Python",
    "r": "R",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "react.js": "React",
    "reactjs": "React",
    "react": "React",
    "node.js": "Node.js",
    "nodejs": "Node.js",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "dl": "Deep Learning",
    "deep learning": "Deep Learning",
    "nlp": "NLP",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "excel": "Excel",
    "powerbi": "Power BI",
    "power bi": "Power BI",
    "tableau": "Tableau",
    "looker": "Looker",
    "aws": "AWS",
    "amazon web services": "AWS",
    "azure": "Azure",
    "gcp": "GCP",
    "google cloud": "GCP",
    "bigquery": "BigQuery",
    "snowflake": "Snowflake",
    "spark": "Apache Spark",
    "pyspark": "PySpark",
    "airflow": "Apache Airflow",
    "dbt": "dbt",
    "etl": "ETL",
    "git": "Git",
    "docker": "Docker",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "pandas": "Pandas",
    "numpy": "NumPy",
    "scikit-learn": "Scikit-learn",
    "sklearn": "Scikit-learn",
    "statistics": "Statistics",
    "a/b testing": "A/B Testing",
    "data visualization": "Data Visualization",
    "java": "Java",
    "c++": "C++",
    "go": "Go",
    "golang": "Go",
    "fastapi": "FastAPI",
    "django": "Django",
    "flask": "Flask",
    "terraform": "Terraform",
    "ci/cd": "CI/CD",
}


class PostingSkills(BaseModel):
    id: str
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)


class BatchSkillExtraction(BaseModel):
    postings: list[PostingSkills] = Field(default_factory=list)


def canonicalize_skill(raw_skill: str) -> str:
    """Map known skill aliases to a single canonical display name."""
    cleaned = re.sub(r"\s+", " ", raw_skill.strip())
    if not cleaned:
        return ""
    return SKILL_ALIASES.get(cleaned.lower(), cleaned)


def _skill_present_in_text(skill: str, raw_skill: str, text_lower: str) -> bool:
    """Verify the extracted skill (or its raw form) actually appears in the posting."""
    candidates = {skill.lower(), raw_skill.strip().lower()}
    # Also allow matching any alias that maps to this canonical skill
    for alias, canon in SKILL_ALIASES.items():
        if canon == skill:
            candidates.add(alias)

    for cand in candidates:
        if not cand:
            continue
        if len(cand) <= 2 and cand.isalpha():
            # Require word boundaries for short tokens like "r" or "go"
            if re.search(rf"(?<![a-z0-9]){re.escape(cand)}(?![a-z0-9])", text_lower):
                return True
        else:
            if re.search(rf"(?<![a-z0-9]){re.escape(cand)}(?![a-z0-9])", text_lower):
                return True
    return False


def _fallback_extract_for_posting(posting: JobPosting) -> tuple[set[str], set[str]]:
    """Deterministic keyword scan used when LLM skill extraction is unavailable."""
    text_lower = f"{posting.title} {posting.description}".lower()
    found: set[str] = set()
    for alias, canon in SKILL_ALIASES.items():
        if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", text_lower):
            found.add(canon)
    return found, set()


def extract_posting_skill_sets(
    postings: list[JobPosting],
    *,
    llm: Any | None = None,
    chunk_size: int = 20,
) -> list[tuple[set[str], set[str]]]:
    """
    Extract grounded (required_skills, preferred_skills) sets per posting.
    Each skill is counted at most once per posting.
    """
    if not postings:
        return []

    client = llm or get_llm()
    posting_by_id = {p.id: p for p in postings}
    results_map: dict[str, tuple[set[str], set[str]]] = {}

    chunks = [postings[start : start + chunk_size] for start in range(0, len(postings), chunk_size)]

    def _process_chunk(chunk: list[JobPosting]) -> dict[str, tuple[set[str], set[str]]]:
        payload = [
            {
                "id": p.id,
                "title": p.title,
                "description": p.description[:600],
            }
            for p in chunk
        ]
        extracted: BatchSkillExtraction | None = None
        try:
            extracted = invoke_structured(
                client,
                BatchSkillExtraction,
                [
                    ("system", SKILL_EXTRACTION_SYSTEM_PROMPT),
                    ("human", json.dumps(payload, ensure_ascii=False)),
                ],
            )
        except Exception as exc:
            logger.warning("Skill extraction LLM chunk failed, using keyword fallback: %s", exc)

        chunk_map: dict[str, tuple[set[str], set[str]]] = {}
        if extracted is not None:
            for item in extracted.postings:
                posting = posting_by_id.get(item.id)
                if posting is None:
                    continue
                text_lower = f"{posting.title} {posting.description}".lower()
                req_set: set[str] = set()
                pref_set: set[str] = set()

                for raw in item.required_skills:
                    canon = canonicalize_skill(raw)
                    if canon and _skill_present_in_text(canon, raw, text_lower):
                        req_set.add(canon)

                for raw in item.preferred_skills:
                    canon = canonicalize_skill(raw)
                    if canon and canon not in req_set and _skill_present_in_text(canon, raw, text_lower):
                        pref_set.add(canon)

                chunk_map[item.id] = (req_set, pref_set)

        for p in chunk:
            if p.id not in chunk_map:
                chunk_map[p.id] = _fallback_extract_for_posting(p)
        return chunk_map

    if len(chunks) == 1:
        results_map.update(_process_chunk(chunks[0]))
    else:
        with ThreadPoolExecutor(max_workers=min(4, len(chunks))) as pool:
            for chunk_map in pool.map(_process_chunk, chunks):
                results_map.update(chunk_map)

    return [results_map[p.id] for p in postings]


def aggregate_skill_counts(
    per_posting_sets: list[tuple[set[str], set[str]]],
    total_postings: int,
    *,
    top_n: int = 15,
) -> list[dict[str, Any]]:
    """Count each skill once per posting and classify as required/preferred/general."""
    total_counts: Counter[str] = Counter()
    req_counts: Counter[str] = Counter()
    pref_counts: Counter[str] = Counter()

    for req_set, pref_set in per_posting_sets:
        combined = req_set | pref_set
        for skill in combined:
            total_counts[skill] += 1
        for skill in req_set:
            req_counts[skill] += 1
        for skill in pref_set - req_set:
            pref_counts[skill] += 1

    ranked: list[dict[str, Any]] = []
    for skill, count in sorted(total_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]:
        if req_counts[skill] >= pref_counts[skill] and req_counts[skill] > 0:
            category = "required"
        elif pref_counts[skill] > req_counts[skill]:
            category = "preferred"
        else:
            category = "general"
        pct = round((count / total_postings) * 100.0, 1) if total_postings > 0 else 0.0
        ranked.append(
            {
                "skill": skill,
                "count": count,
                "percentage": pct,
                "category": category,
            }
        )
    return ranked


def analyze_skills(
    postings: list[JobPosting],
    *,
    llm: Any | None = None,
) -> list[dict[str, Any]]:
    """Extract, ground, canonicalize, and rank skills across postings."""
    per_posting = extract_posting_skill_sets(postings, llm=llm)
    return aggregate_skill_counts(per_posting, len(postings))
