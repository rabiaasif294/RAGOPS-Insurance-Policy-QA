
import pytest
from types import SimpleNamespace

from pydantic import ValidationError

from src.api import QuestionRequest
from rag_pipeline import (
    EmptyGeminiResponseError,
    extract_gemini_error_status,
    is_retryable_gemini_error,
    generate_answer,
)


# --------------------------------------------------
# 1. API REQUEST VALIDATION
# --------------------------------------------------

def test_valid_question_request():
    request = QuestionRequest(
        question="Does insurance cover fire damage?"
    )

    assert request.top_k == 5


@pytest.mark.parametrize("question", ["", "Hi"])
def test_rejects_short_questions(question):
    with pytest.raises(ValidationError):
        QuestionRequest(question=question)


def test_rejects_question_over_1000_characters():
    with pytest.raises(ValidationError):
        QuestionRequest(question="A" * 1001)


@pytest.mark.parametrize("top_k", [0, 11])
def test_rejects_invalid_top_k(top_k):
    with pytest.raises(ValidationError):
        QuestionRequest(
            question="Does insurance cover fire?",
            top_k=top_k,
        )


# --------------------------------------------------
# 2. GEMINI ERROR CLASSIFICATION
# --------------------------------------------------

def test_extracts_retryable_http_status():
    error = Exception("HTTP error code 503")

    assert extract_gemini_error_status(error) == 503


def test_identifies_timeout_as_retryable():
    class APITimeoutError(Exception):
        pass

    assert is_retryable_gemini_error(
        APITimeoutError("Request timed out")
    )


def test_does_not_retry_authentication_errors():
    error = Exception("Invalid API key")

    assert not is_retryable_gemini_error(error)


# --------------------------------------------------
# 3. GEMINI FALLBACK
# --------------------------------------------------

class FakeInteractions:

    def __init__(self, fail_primary=False, empty_primary=False):
        self.calls = []
        self.fail_primary = fail_primary
        self.empty_primary = empty_primary

    def create(self, **kwargs):
        model = kwargs["model"]
        self.calls.append(model)

        if model == "primary" and self.fail_primary:
            class APITimeoutError(Exception):
                pass

            raise APITimeoutError("Temporary timeout")

        if model == "primary" and self.empty_primary:
            return SimpleNamespace(output_text="")

        return SimpleNamespace(
            output_text="The policy covers fire damage. [S1]"
        )


def test_uses_fallback_after_primary_timeout():
    interactions = FakeInteractions(fail_primary=True)
    client = SimpleNamespace(interactions=interactions)

    answer, model = generate_answer(
        question="Does insurance cover fire?",
        context="Policy excerpt: Fire damage is covered. [S1]",
        gemini_client=client,
        model_name="primary",
        fallback_model_name="fallback",
        return_model=True,
    )

    assert model == "fallback"
    assert "fire damage" in answer
    assert interactions.calls == ["primary", "fallback"]


def test_uses_fallback_after_empty_response():
    interactions = FakeInteractions(empty_primary=True)
    client = SimpleNamespace(interactions=interactions)

    answer, model = generate_answer(
        question="Does insurance cover fire?",
        context="Policy excerpt: Fire damage is covered. [S1]",
        gemini_client=client,
        model_name="primary",
        fallback_model_name="fallback",
        return_model=True,
    )

    assert model == "fallback"
    assert answer
    assert interactions.calls == ["primary", "fallback"]


def test_does_not_use_fallback_for_permanent_error():
    interactions = FakeInteractions()
    client = SimpleNamespace(interactions=interactions)

    def fail_permanently(**kwargs):
        interactions.calls.append(kwargs["model"])
        raise ValueError("Invalid request")

    interactions.create = fail_permanently

    with pytest.raises(ValueError):
        generate_answer(
            question="Does insurance cover fire?",
            context="Policy excerpt.",
            gemini_client=client,
            model_name="primary",
            fallback_model_name="fallback",
        )

    assert interactions.calls == ["primary"]
