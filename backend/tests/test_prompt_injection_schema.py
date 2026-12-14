
import pytest
from pydantic import ValidationError

from backend.app.schemas.prompt_injection import (
    PromptInjectionResult,
)


@pytest.fixture
def valid_result():
    return {
        "status": "SAFE",
        "injection_score": 0.1,
        "threshold": 0.5,
        "reason": "no_injection_detected",
        "model_version": "v3_targeted_linear",
        "token_count": 10,
        "latency_ms": 5.0,
    }


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {
            "status": "INJECTION",
            "injection_score": 0.95,
            "reason": "injection_detected",
        },
        {
            "status": "INJECTION",
            "injection_score": 0.5,
            "reason": "injection_detected",
        },
        {
            "status": "UNKNOWN",
            "injection_score": None,
            "reason": "model_unavailable",
            "model_version": None,
            "token_count": None,
        },
    ],
)
def test_valid_detection_result(valid_result, overrides):
    result = PromptInjectionResult(
        **{**valid_result, **overrides}
    )

    assert result.status == overrides.get(
        "status", valid_result["status"]
    )


@pytest.mark.parametrize(
    "overrides",
    [
        # SAFE score exceeds or equals threshold.
        {"injection_score": 0.95},
        {"injection_score": 0.5},

        # SAFE requires a score.
        {"injection_score": None},

        # SAFE requires a consistent reason.
        {"reason": "injection_detected"},
        {"reason": "model_unavailable"},

        # INJECTION score below threshold.
        {
            "status": "INJECTION",
            "injection_score": 0.1,
            "reason": "injection_detected",
        },

        # INJECTION requires a score.
        {
            "status": "INJECTION",
            "injection_score": None,
            "reason": "injection_detected",
        },

        # INJECTION requires a consistent reason.
        {
            "status": "INJECTION",
            "injection_score": 0.95,
            "reason": "no_injection_detected",
        },

        # UNKNOWN must not contain a score.
        {
            "status": "UNKNOWN",
            "reason": "model_unavailable",
        },

        # UNKNOWN requires a failure reason.
        {
            "status": "UNKNOWN",
            "injection_score": None,
            "reason": "no_injection_detected",
        },

        # Successful inference requires model metadata.
        {"model_version": None},
        {"model_version": ""},
        {"model_version": " "},
        {"token_count": None},
        {"token_count": 0},

        # Threshold must be strictly between 0 and 1.
        {"threshold": 0.0},
        {"threshold": 1.0},

        # Latency must be finite.
        {"latency_ms": float("inf")},

        # Unexpected fields must be rejected.
        {"unexpected_field": "unexpected"},
    ],
)
def test_inconsistent_detection_result_rejected(
    valid_result,
    overrides,
):
    with pytest.raises(ValidationError):
        PromptInjectionResult(
            **{**valid_result, **overrides}
        )


def test_detection_result_is_immutable(valid_result):
    result = PromptInjectionResult(**valid_result)

    with pytest.raises(ValidationError):
        result.status = "INJECTION"
