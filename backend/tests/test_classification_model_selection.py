import json
from hashlib import sha256
from unittest.mock import patch

import httpx
import pytest

from backend.app.guardrails.reference_payload_guardrail import (
    prepare_reference_payload,
)
from backend.app.services.llm.few_shot_classification_prompts import (
    SYSTEM_PROMPT_FEW_SHOT_REFERENCE,
)
from backend.app.services.reference_classification_service import (
    MODEL,
    SUPPORTED_MODELS,
    classify_reference_message,
)

SERVICE = "backend.app.services.reference_classification_service"

MODEL_120B = "openai/gpt-oss-120b"
MODEL_20B = "openai/gpt-oss-20b"

MESSAGE = "Your payment has been processed."

PROMPT_VERSION = "v3_few_shot_reference"


@pytest.fixture
def approved_payload():
    screened, payload = prepare_reference_payload(MESSAGE)

    return {
        "screened": screened,
        "payload": payload,
        "sha256": sha256(
            payload.encode("utf-8")
        ).hexdigest(),
    }


@pytest.fixture
def valid_provider_response():
    classification = {
        "classification": "potentially_legitimate",
        "risk_level": "low",
        "scam_types": [],
        "indicators": [],
        "summary": (
            "The message appears to be a routine "
            "payment confirmation."
        ),
        "recommended_actions": [
            "Verify the payment through official channels."
        ],
        "limitations": [
            "Sender identity has not been independently verified."
        ],
    }

    return httpx.Response(
        status_code=200,
        request=httpx.Request(
            method="POST",
            url="https://api.groq.com/openai/v1/chat/completions",
        ),
        json={
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": json.dumps(classification),
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 50,
            },
        },
    )


def test_default_model_is_120b():
    assert MODEL == MODEL_120B


def test_supported_models():
    assert SUPPORTED_MODELS == frozenset({
        MODEL_120B,
        MODEL_20B,
    })


@pytest.mark.parametrize(
    "model",
    [
        "unsupported-model",
        "",
        None,
        123,
        [],
    ],
)
def test_unsupported_model_rejected(model):
    with patch(f"{SERVICE}.httpx.post") as provider:
        with pytest.raises(
            ValueError,
            match="Unsupported classification model",
        ):
            classify_reference_message(
                MESSAGE,
                detector=None,
                model=model,
            )

        provider.assert_not_called()


@pytest.mark.parametrize(
    "model",
    [MODEL_120B, MODEL_20B],
)
def test_offline_model_selection(
    model,
    approved_payload,
):
    with patch(f"{SERVICE}.httpx.post") as provider:
        result = classify_reference_message(
            MESSAGE,
            detector=None,
            allow_external=False,
            prompt_version=PROMPT_VERSION,
            approved_payload_sha256=approved_payload["sha256"],
            enable_prompt_injection_detection=False,
            model=model,
        )

        assert result.status == "external_disabled"
        assert result.attempts == 0
        assert result.injection_status == "SKIPPED"

        provider.assert_not_called()


@pytest.mark.parametrize(
    "model",
    [MODEL_120B, MODEL_20B],
)
def test_provider_receives_selected_model(
    model,
    approved_payload,
    valid_provider_response,
    monkeypatch,
):
    monkeypatch.setenv(
        "GROQ_API_KEY",
        "test-key",
    )

    with patch(
        f"{SERVICE}.httpx.post",
        return_value=valid_provider_response,
    ) as provider:
        result = classify_reference_message(
            MESSAGE,
            detector=None,
            allow_external=True,
            prompt_version=PROMPT_VERSION,
            approved_payload_sha256=approved_payload["sha256"],
            enable_prompt_injection_detection=False,
            model=model,
        )

        assert result.status == "completed", (
            f"Status: {result.status}, "
            f"Failure reason: {result.failure_reason}, "
            f"HTTP status: {result.http_status}, "
            f"Validation errors: {result.validation_error_types}"
        )
        assert result.attempts == 1

        assert (
            result.assessment.classification
            == "potentially_legitimate"
        )

        provider.assert_called_once()

        request_body = provider.call_args.kwargs["json"]

        assert request_body["model"] == model
        assert request_body["temperature"] == 0.2
        assert request_body["max_tokens"] == 3000

        assert request_body["response_format"] == {
            "type": "json_object"
        }

        assert (
            request_body["messages"][0]["content"]
            == SYSTEM_PROMPT_FEW_SHOT_REFERENCE
        )

        assert (
            request_body["messages"][1]["content"]
            == approved_payload["payload"]
        )

        assert result.prompt_tokens == 100
        assert result.completion_tokens == 50


def test_default_provider_model(
    approved_payload,
    valid_provider_response,
    monkeypatch,
):
    monkeypatch.setenv(
        "GROQ_API_KEY",
        "test-key",
    )

    with patch(
        f"{SERVICE}.httpx.post",
        return_value=valid_provider_response,
    ) as provider:
        result = classify_reference_message(
            MESSAGE,
            detector=None,
            allow_external=True,
            prompt_version=PROMPT_VERSION,
            approved_payload_sha256=approved_payload["sha256"],
            enable_prompt_injection_detection=False,
        )

        assert result.status == "completed"

        assert (
            provider.call_args.kwargs["json"]["model"]
            == MODEL_120B
        )


@pytest.mark.parametrize(
    "model",
    [MODEL_120B, MODEL_20B],
)
@pytest.mark.parametrize(
    "approval",
    [None, "", "incorrect-hash"],
)
def test_payload_approval_remains_mandatory(
    model,
    approval,
):
    with patch(f"{SERVICE}.httpx.post") as provider:
        result = classify_reference_message(
            MESSAGE,
            detector=None,
            allow_external=True,
            prompt_version=PROMPT_VERSION,
            approved_payload_sha256=approval,
            enable_prompt_injection_detection=False,
            model=model,
        )

        assert result.status == "approval_mismatch"
        assert result.attempts == 0

        provider.assert_not_called()


@pytest.mark.parametrize(
    "model",
    [MODEL_120B, MODEL_20B],
)
def test_guardrail_failure_blocks_provider(
    model,
    approved_payload,
):
    with patch(f"{SERVICE}.httpx.post") as provider:
        result = classify_reference_message(
            MESSAGE,
            detector=None,
            allow_external=True,
            prompt_version=PROMPT_VERSION,
            approved_payload_sha256=approved_payload["sha256"],
            enable_prompt_injection_detection=True,
            model=model,
        )

        assert result.status == "guardrail_failure"
        assert result.attempts == 0

        provider.assert_not_called()