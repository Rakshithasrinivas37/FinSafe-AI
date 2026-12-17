import json

import pytest
from pydantic import ValidationError

from backend.app.services.evidence_candidate_service import (
    generate_evidence_candidates,
)
from backend.app.services.reference_classification_policy import (
    ReferenceClassificationError,
    validate_reference_classification,
)

MESSAGE = (
    "Your account will be suspended. "
    "Transfer [AMOUNT] immediately."
)


def build_response(evidence_ids=None):
    return {
        "classification": "likely_scam",
        "risk_level": "high",
        "scam_types": ["payment_fraud"],
        "indicators": [
            {
                "category": "transaction_request",
                "evidence_ids": (
                    evidence_ids
                    if evidence_ids is not None
                    else ["E002"]
                ),
                "explanation": (
                    "The message requests a money transfer."
                ),
            }
        ],
        "summary": "The message contains financial risk.",
        "recommended_actions": [
            "Verify the request independently."
        ],
        "limitations": [
            "The sender identity is unverified."
        ],
    }


def test_candidate_generation():
    candidates = generate_evidence_candidates(MESSAGE)

    assert len(candidates) == 2
    assert candidates[0].id == "E001"
    assert candidates[1].id == "E002"

    assert candidates[0].text == (
        "Your account will be suspended."
    )

    assert candidates[1].text == (
        "Transfer [AMOUNT] immediately."
    )


@pytest.mark.parametrize(
    "message",
    [
        MESSAGE,
        "Never share your OTP or password.",
        "Payment received.\nThank you.",
        "付款成功。 谢谢。",
        "Your balance is [AMOUNT].",
        "a" * 1200,
        "  Payment received.  ",
    ],
)
def test_exact_character_offsets(message):
    candidates = generate_evidence_candidates(message)

    assert candidates

    for candidate in candidates:
        assert candidate.text == message[
            candidate.start:candidate.end
        ]

        assert len(candidate.text) <= 512


def test_deterministic_generation():
    assert (
        generate_evidence_candidates(MESSAGE)
        == generate_evidence_candidates(MESSAGE)
    )


@pytest.mark.parametrize(
    "message",
    ["", " ", None, 123, "a" * 8193],
)
def test_invalid_messages(message):
    with pytest.raises(ValueError):
        generate_evidence_candidates(message)


def test_negation_preserved():
    message = (
        "Never share your OTP or disclose your PIN."
    )

    candidates = generate_evidence_candidates(message)

    assert len(candidates) == 1
    assert candidates[0].text == message


def test_reference_resolution():
    result = validate_reference_classification(
        json.dumps(build_response()),
        screened_message=MESSAGE,
    )

    assert result.classification == "likely_scam"

    assert result.indicators[0].evidence == (
        "Transfer [AMOUNT] immediately."
    )


def test_multiple_reference_resolution():
    response = build_response(["E001", "E002"])

    result = validate_reference_classification(
        json.dumps(response),
        screened_message=MESSAGE,
    )

    assert result.indicators[0].evidence == MESSAGE


def test_reference_order():
    response = build_response(["E002", "E001"])

    result = validate_reference_classification(
        json.dumps(response),
        screened_message=MESSAGE,
    )

    assert result.indicators[0].evidence == MESSAGE


def test_unknown_reference_rejected():
    response = build_response(["E999"])

    with pytest.raises(
        ReferenceClassificationError,
        match="Unknown evidence reference",
    ):
        validate_reference_classification(
            json.dumps(response),
            screened_message=MESSAGE,
        )


def test_duplicate_reference_rejected():
    response = build_response(["E002", "E002"])

    with pytest.raises(
        ReferenceClassificationError,
        match="Duplicate evidence references",
    ):
        validate_reference_classification(
            json.dumps(response),
            screened_message=MESSAGE,
        )


def test_empty_references_rejected():
    response = build_response([])

    with pytest.raises(ValidationError):
        validate_reference_classification(
            json.dumps(response),
            screened_message=MESSAGE,
        )


def test_invalid_reference_format():
    response = build_response(["INVALID"])

    with pytest.raises(ValidationError):
        validate_reference_classification(
            json.dumps(response),
            screened_message=MESSAGE,
        )


def test_oversized_resolved_evidence():
    message = "a" * 400 + ". " + "b" * 400

    response = build_response(["E001", "E002"])

    with pytest.raises(
        ReferenceClassificationError,
        match="Resolved evidence exceeds length limit",
    ):
        validate_reference_classification(
            json.dumps(response),
            screened_message=message,
        )


def test_additional_fields_rejected():
    response = build_response()
    response["unexpected"] = True

    with pytest.raises(ValidationError):
        validate_reference_classification(
            json.dumps(response),
            screened_message=MESSAGE,
        )


def test_oversized_response_rejected():
    with pytest.raises(
        ReferenceClassificationError,
        match="Response size exceeded",
    ):
        validate_reference_classification(
            "a" * 65537,
            screened_message=MESSAGE,
        )