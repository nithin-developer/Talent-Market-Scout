"""NVIDIA NIM LLM client factory and structured-output helper."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Any, TypeVar

from langchain_nvidia_ai_endpoints import ChatNVIDIA
from pydantic import BaseModel

from app.config import get_settings

T = TypeVar("T", bound=BaseModel)
_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*\}|\[.*\])\s*```", re.DOTALL)


@lru_cache(maxsize=1)
def get_llm() -> ChatNVIDIA:
    """Return a cached ChatNVIDIA client configured from centralized settings."""
    cfg = get_settings()
    return ChatNVIDIA(
        model=cfg.nvidia_model,
        api_key=cfg.nvidia_api_key,
        base_url=cfg.nvidia_base_url,
        temperature=0,
        max_completion_tokens=4096,
        timeout=45,
    )


def _extract_json_text(raw: str) -> str:
    text = raw.strip()
    match = _JSON_BLOCK_RE.search(text)
    if match:
        return match.group(1)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return text[start : end + 1]
    return text


def invoke_structured(client: Any, schema: type[T], messages: list[Any]) -> T:
    """
    Invoke `client` for a Pydantic schema.
    Tries `with_structured_output(schema)` first; if the NIM backend rejects
    `guided_json` (HTTP 400) or returns None, falls back to plain JSON prompting
    validated by Pydantic.
    """
    try:
        structured = client.with_structured_output(schema)
        res = structured.invoke(messages)
        if isinstance(res, schema):
            return res
        if isinstance(res, dict):
            return schema.model_validate(res)
    except Exception:
        pass

    schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
    json_messages = [
        *messages,
        (
            "human",
            "Respond ONLY with a single valid JSON object matching this JSON Schema "
            f"(no markdown, no extra text):\n{schema_json}",
        ),
    ]
    raw_msg = client.invoke(json_messages)
    content = raw_msg.content if hasattr(raw_msg, "content") else str(raw_msg)
    return schema.model_validate_json(_extract_json_text(str(content)))
