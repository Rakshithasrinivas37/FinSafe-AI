
import pytest
from pydantic import ValidationError

from backend.app.schemas.llm_response import (
    EvidenceExplanation,
    LLMStructuredResponse,
)


def create_valid_response():
    return {
        "summary": "Potential warning signs were detected.",
        "indicator_explanations": [
            {
                "evidence_id": "E001",
                "explanation": "Creates pressure to act.",
            },
            {
                "evidence_id": "E002",
                "explanation": "The destination is uncertain.",
            },
        ],
        "recommended_actions": [
            "Verify the request independently.",
        ],
        "limitations": (
            "Detection results do not prove fraud."
        ),
    }


def test_valid_structured_response():
    result = LLMStructuredResponse.model_validate(
        create_valid_response()
    )

    assert len(result.indicator_explanations) == 2
    assert result.indicator_explanations[0].evidence_id == "E001"


def test_response_without_indicators():
    data = create_valid_response()
    data["indicator_explanations"] = []

    result = LLMStructuredResponse.model_validate(data)

    assert result.indicator_explanations == []


@pytest.mark.parametrize(
    "evidence_id",
    ["E001", "E025", "E999", "E1000"],
)
def test_valid_evidence_ids(evidence_id):
    result = EvidenceExplanation(
        evidence_id=evidence_id,
        explanation="Potential warning sign.",
    )

    assert result.evidence_id == evidence_id


@pytest.mark.parametrize(
    "evidence_id",
    ["", "E1", "001", "URL001", "e001"],
)
def test_invalid_evidence_ids(evidence_id):
    with pytest.raises(ValidationError):
        EvidenceExplanation(
            evidence_id=evidence_id,
            explanation="Potential warning sign.",
        )


@pytest.mark.parametrize(
    "explanation",
    ["", " ", "\n\t"],
)
def test_empty_explanation(explanation):
    with pytest.raises(ValidationError):
        EvidenceExplanation(
            evidence_id="E001",
            explanation=explanation,
        )


def test_duplicate_evidence_ids():
    data = create_valid_response()

    data["indicator_explanations"].append(
        {
            "evidence_id": "E001",
            "explanation": "Another explanation.",
        }
    )

    with pytest.raises(
        ValidationError,
        match="Duplicate evidence IDs",
    ):
        LLMStructuredResponse.model_validate(data)


@pytest.mark.parametrize(
    "field",
    [
        "summary",
        "indicator_explanations",
        "recommended_actions",
        "limitations",
    ],
)
def test_missing_required_fields(field):
    data = create_valid_response()
    del data[field]

    with pytest.raises(ValidationError):
        LLMStructuredResponse.model_validate(data)


@pytest.mark.parametrize(
    "field",
    ["summary", "limitations"],
)
def test_empty_text_fields(field):
    data = create_valid_response()
    data[field] = "   "

    with pytest.raises(ValidationError):
        LLMStructuredResponse.model_validate(data)


def test_empty_recommended_action():
    data = create_valid_response()
    data["recommended_actions"] = ["   "]

    with pytest.raises(ValidationError):
        LLMStructuredResponse.model_validate(data)


def test_unexpected_response_field():
    data = create_valid_response()
    data["risk_level"] = "low"

    with pytest.raises(ValidationError):
        LLMStructuredResponse.model_validate(data)


def test_unexpected_evidence_field():
    with pytest.raises(ValidationError):
        EvidenceExplanation(
            evidence_id="E001",
            explanation="Potential warning sign.",
            category="urgency",
        )


def test_whitespace_is_removed():
    result = EvidenceExplanation(
        evidence_id="E001",
        explanation="  Verify independently.  ",
    )

    assert result.explanation == "Verify independently."


def test_empty_recommended_actions_list():
    data = create_valid_response()
    data["recommended_actions"] = []

    result = LLMStructuredResponse.model_validate(data)

    assert result.recommended_actions == []


def test_response_serialization():
    data = create_valid_response()

    result = LLMStructuredResponse.model_validate(data)

    assert result.model_dump() == data
