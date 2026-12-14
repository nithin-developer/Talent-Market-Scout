"""Phase 5 tests: request validation and LLM clarity assessment."""

from typing import Any

from app.agent.nodes import ClarityAssessment, assess_clarity, validate_request
from app.agent.state import create_initial_state


class _FakeStructuredLLM:
    def __init__(self, response: Any = None, exc: Exception | None = None) -> None:
        self._response = response
        self._exc = exc

    def with_structured_output(self, _schema: Any) -> "_FakeStructuredLLM":
        return self

    def invoke(self, _messages: Any) -> Any:
        if self._exc is not None:
            raise self._exc
        return self._response


def test_validate_request_strips_whitespace_and_lowercases_country() -> None:
    state = create_initial_state(
        {"role": "  Data Analyst  ", "location": " Bangalore ", "country": "IN", "seniority": " "}
    )
    update = validate_request(state)
    assert update["request"] == {"role": "Data Analyst", "location": "Bangalore", "country": "in"}


def test_assess_clarity_clear_request() -> None:
    state = create_initial_state({"role": "Data Analyst", "location": "Bangalore"})
    fake_llm = _FakeStructuredLLM(
        ClarityAssessment(
            is_clear=True,
            missing_information=[],
            questions=[],
            normalized_country="in",
        )
    )
    out = assess_clarity(state, llm=fake_llm)
    assert out["is_clear"] is True
    assert out["clarification_questions"] == []
    assert out["request"]["country"] == "in"


def test_assess_clarity_ambiguous_request_caps_questions_at_three() -> None:
    state = create_initial_state({"role": "Engineer", "location": "Texas"})
    fake_llm = _FakeStructuredLLM(
        ClarityAssessment(
            is_clear=False,
            missing_information=["engineering_discipline", "city", "seniority", "work_mode"],
            questions=[
                "Which engineering discipline (Software, Mechanical, Civil, Electrical)?",
                "Which city in Texas or entire Texas?",
                "What seniority level?",
                "Remote or on-site?",
            ],
            normalized_country="us",
        )
    )
    out = assess_clarity(state, llm=fake_llm)
    assert out["is_clear"] is False
    assert len(out["clarification_questions"]) == 3
    assert out["request"]["country"] == "us"


def test_assess_clarity_missing_core_fields_skips_llm() -> None:
    state = create_initial_state({"role": "", "location": "Bangalore"})
    out = assess_clarity(state, llm=_FakeStructuredLLM(exc=RuntimeError("should not be called")))
    assert out["is_clear"] is False
    assert "role" in out["missing_information"]
    assert len(out["clarification_questions"]) == 1


def test_assess_clarity_handles_llm_error_with_fallback() -> None:
    state = create_initial_state({"role": "Data Analyst", "location": "Bangalore", "country": "in"})
    out = assess_clarity(state, llm=_FakeStructuredLLM(exc=ValueError("bad JSON")))
    assert out["is_clear"] is True
    assert len(out["errors"]) == 1
