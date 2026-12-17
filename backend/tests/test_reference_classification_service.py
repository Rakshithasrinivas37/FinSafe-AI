import json
from hashlib import sha256
from unittest.mock import patch

import pytest

from backend.app.guardrails.reference_payload_guardrail import (
    prepare_reference_payload,
)
from backend.app.schemas.financial_classification import (
    FinancialClassification,
)
from backend.app.services.llm.classification_prompts import (
    get_prompt_sha256,
)
from backend.app.services.llm.reference_classification_prompts import (
    SYSTEM_PROMPT_REFERENCE,
    get_reference_prompt_sha256,
)
from backend.app.services.reference_classification_service import (
    classify_reference_message,
)

MESSAGE = (
    "Your account will be suspended. "
    "Transfer money immediately."
)

BASELINE_V2_HASH = (
    "aecfe009bef2b54e35c2c7678dfc058ac"
    "914e6e5fab4f2ea31b55b766c8acb4c"
)


def payload_hash():
    _, payload = prepare_reference_payload(MESSAGE)

    return sha256(
        payload.encode("utf-8")
    ).hexdigest()


def test_v2_baseline_unchanged():
    assert get_prompt_sha256("v2") == BASELINE_V2_HASH


def test_reference_prompt_is_different():
    assert (
        get_reference_prompt_sha256()
        != BASELINE_V2_HASH
    )


def test_reference_prompt_contains_ids():
    assert "evidence_ids" in SYSTEM_PROMPT_REFERENCE
    assert "evidence_candidates" in SYSTEM_PROMPT_REFERENCE


def test_payload_structure():
    screened, payload = prepare_reference_payload(
        MESSAGE
    )

    data = json.loads(payload)

    assert data["message"] == screened
    assert data["evidence_candidates"]

    for candidate in data["evidence_candidates"]:
        assert candidate["text"] == screened[
            candidate["start"]:candidate["end"]
        ]


def test_payload_deterministic():
    assert (
        prepare_reference_payload(MESSAGE)
        == prepare_reference_payload(MESSAGE)
    )


def test_offline_execution():
    with patch(
        "backend.app.services."
        "reference_classification_service.httpx.post"
    ) as post:

        result = classify_reference_message(
            MESSAGE,
            detector=None,
            allow_external=False,
            approved_payload_sha256=payload_hash(),
            enable_prompt_injection_detection=False,
        )

        assert result.status == "external_disabled"
        assert result.injection_status == "SKIPPED"
        assert result.attempts == 0

        post.assert_not_called()


@pytest.mark.parametrize(
    "approved_hash",
    [None, "", "incorrect_hash"],
)
def test_invalid_approval_blocks_external_execution(
    approved_hash,
):
    with patch(
        "backend.app.services."
        "reference_classification_service.httpx.post"
    ) as post:

        result = classify_reference_message(
            MESSAGE,
            detector=None,
            allow_external=True,
            approved_payload_sha256=approved_hash,
            enable_prompt_injection_detection=False,
        )

        assert result.status == "approval_mismatch"
        assert result.attempts == 0

        post.assert_not_called()


def test_detector_failure_blocks_execution():
    with patch(
        "backend.app.services."
        "reference_classification_service.httpx.post"
    ) as post:

        result = classify_reference_message(
            MESSAGE,
            detector=None,
            allow_external=True,
            approved_payload_sha256=payload_hash(),
        )

        assert result.status == "guardrail_failure"
        assert result.attempts == 0

        post.assert_not_called()


def build_provider_response(evidence_id):
    return {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "content": json.dumps({
                        "classification": "likely_scam",
                        "risk_level": "high",
                        "scam_types": ["payment_fraud"],
                        "indicators": [
                            {
                                "category": "transaction_request",
                                "evidence_ids": [evidence_id],
                                "explanation": (
                                    "Requests a money transfer."
                                ),
                            }
                        ],
                        "summary": "Potential financial risk.",
                        "recommended_actions": [
                            "Verify independently."
                        ],
                        "limitations": [
                            "Sender identity is unverified."
                        ],
                    })
                },
            }
        ],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 50,
        },
    }


@pytest.mark.parametrize(
    "evidence_id,expected_status",
    [
        ("E002", "completed"),
        ("E999", "invalid_response"),
    ],
)
def test_mocked_provider(
    monkeypatch,
    evidence_id,
    expected_status,
):
    import httpx

    monkeypatch.setenv(
        "GROQ_API_KEY",
        "test-key",
    )

    response = httpx.Response(
        200,
        json=build_provider_response(evidence_id),
        request=httpx.Request(
            "POST",
            "https://api.groq.com/openai/v1/chat/completions",
        ),
    )

    with patch(
        "backend.app.services."
        "reference_classification_service.httpx.post",
        return_value=response,
    ) as post:

        result = classify_reference_message(
            MESSAGE,
            detector=None,
            allow_external=True,
            approved_payload_sha256=payload_hash(),
            enable_prompt_injection_detection=False,
        )

        assert result.status == expected_status, (
            f"Status: {result.status}, "
            f"Failure reason: {result.failure_reason}, "
            f"Validation errors: {result.validation_error_types}"
        )
        assert result.attempts == 1
        assert result.prompt_tokens == 100
        assert result.completion_tokens == 50

        assert isinstance(
            result.assessment,
            FinancialClassification,
        )

        post.assert_called_once()

        if expected_status == "completed":
            assert (
                result.assessment.indicators[0].evidence
                == "Transfer money immediately."
            )
        else:
            assert (
                result.failure_reason
                == "invalid_evidence_reference"
            )
            assert (
                result.assessment.classification
                == "uncertain"
            )