
import pytest

from backend.app.schemas.llm_evidence import LLMEvidence
from backend.app.schemas.llm_response import (
    EvidenceExplanation,
    LLMStructuredResponse,
)
from backend.app.services.llm.evidence_validator import (
    EvidenceValidationError,
    validate_evidence_references,
)


def create_evidence(evidence_ids):
    return [
        LLMEvidence(
            evidence_id=evidence_id,
            source="text",
            category="urgency",
            evidence="Language creating pressure",
        )
        for evidence_id in evidence_ids
    ]


def create_response(evidence_ids):
    return LLMStructuredResponse(
        summary="Potential warning signs were detected.",
        indicator_explanations=[
            EvidenceExplanation(
                evidence_id=evidence_id,
                explanation="Verify independently.",
            )
            for evidence_id in evidence_ids
        ],
        recommended_actions=[
            "Verify the request independently."
        ],
        limitations="Detection does not prove fraud.",
    )


@pytest.mark.parametrize(
    ("expected_ids", "returned_ids"),
    [
        ([], []),
        (["E001"], ["E001"]),
        (
            ["E001", "E002"],
            ["E001", "E002"],
        ),
        (
            ["E001", "E002"],
            ["E002", "E001"],
        ),
    ],
)
def test_valid_evidence_references(
    expected_ids,
    returned_ids,
):
    validate_evidence_references(
        create_response(returned_ids),
        create_evidence(expected_ids),
    )


@pytest.mark.parametrize(
    ("expected_ids", "returned_ids"),
    [
        (["E001"], []),
        ([], ["E001"]),
        (
            ["E001", "E002"],
            ["E001"],
        ),
        (
            ["E001", "E002"],
            ["E001", "E999"],
        ),
        (
            ["E001"],
            ["E001", "E002"],
        ),
    ],
)
def test_invalid_evidence_references(
    expected_ids,
    returned_ids,
):
    with pytest.raises(EvidenceValidationError):
        validate_evidence_references(
            create_response(returned_ids),
            create_evidence(expected_ids),
        )


def test_duplicate_prepared_evidence_ids():
    with pytest.raises(
        EvidenceValidationError,
        match="duplicate IDs",
    ):
        validate_evidence_references(
            create_response(["E001"]),
            create_evidence(["E001", "E001"]),
        )


def test_duplicate_returned_evidence_ids():
    response = create_response(["E001"])

    response.indicator_explanations.append(
        EvidenceExplanation(
            evidence_id="E001",
            explanation="Duplicate explanation.",
        )
    )

    with pytest.raises(EvidenceValidationError):
        validate_evidence_references(
            response,
            create_evidence(["E001"]),
        )
