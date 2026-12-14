
import logging

import pytest

from backend.app.schemas.message import MessageAnalysisRequest
from backend.app.schemas.prompt_injection import PromptInjectionResult
from backend.app.services import message_service
from backend.app.services.llm.llm_service import LLMServiceError

SENSITIVE_MESSAGE = (
    "Send your OTP 654321 immediately. "
    "Visit http://bit.ly/private-path?token=secret123"
)

SENSITIVE_VALUES = (
    SENSITIVE_MESSAGE,
    "654321",
    "bit.ly",
    "private-path",
    "secret123",
    "synthetic-api-key",
)


def assert_no_sensitive_logs(caplog):
    for value in SENSITIVE_VALUES:
        assert value not in caplog.text


@pytest.mark.parametrize(
    ("status", "score", "reason"),
    [
        ("SAFE", 0.1, "no_injection_detected"),
        ("INJECTION", 0.95, "injection_detected"),
        ("UNKNOWN", None, "model_unavailable"),
    ],
)
def test_guardrail_decision_logging_is_private(
    caplog,
    monkeypatch,
    mock_detector,
    status,
    score,
    reason,
):
    caplog.set_level(logging.INFO)

    mock_detector.detect.return_value = (
        PromptInjectionResult(
            status=status,
            injection_score=score,
            threshold=0.5,
            reason=reason,
            model_version="test-model",
            token_count=20,
            latency_ms=10.0,
        )
    )

    def fake_llm(*args, **kwargs):
        return "Synthetic explanation."

    monkeypatch.setattr(
        message_service,
        "generate_structured_explanation",
        fake_llm,
    )

    result = message_service.analyze_message(
        MessageAnalysisRequest(
            message=SENSITIVE_MESSAGE,
        ),
        detector=mock_detector,
    )

    assert result.status == "completed"

    assert f"status={status}" in caplog.text

    assert (
        f"external_llm_allowed={status == 'SAFE'}"
        in caplog.text
    )

    assert f"reason={reason}" in caplog.text
    assert "token_count=20" in caplog.text
    assert "latency_ms=10.00" in caplog.text

    if status == "SAFE":
        assert (
            "LLM explanation generated successfully."
            in caplog.text
        )
    else:
        assert (
            "External LLM execution blocked"
            in caplog.text
        )

        assert (
            "LLM explanation generated successfully."
            not in caplog.text
        )

    assert_no_sensitive_logs(caplog)


def test_classifier_exception_logging_is_private(
    caplog,
    mock_detector,
):
    caplog.set_level(logging.INFO)

    mock_detector.detect.side_effect = RuntimeError(
        SENSITIVE_MESSAGE
    )

    result = message_service.analyze_message(
        MessageAnalysisRequest(
            message=SENSITIVE_MESSAGE,
        ),
        detector=mock_detector,
    )

    assert result.status == "completed"

    assert result.analysis == (
        result.risk_assessment.explanation
    )

    assert "RuntimeError" in caplog.text
    assert "external_llm_allowed=False" in caplog.text

    assert_no_sensitive_logs(caplog)


def test_llm_exception_logging_is_private(
    caplog,
    monkeypatch,
    mock_detector,
):
    caplog.set_level(logging.INFO)

    def failing_llm(*args, **kwargs):
        raise LLMServiceError(
            f"{SENSITIVE_MESSAGE} synthetic-api-key"
        )

    monkeypatch.setattr(
        message_service,
        "generate_structured_explanation",
        failing_llm,
    )

    result = message_service.analyze_message(
        MessageAnalysisRequest(
            message=SENSITIVE_MESSAGE,
        ),
        detector=mock_detector,
    )

    assert result.status == "completed"

    assert result.analysis == (
        result.risk_assessment.explanation
    )

    assert "LLM explanation failed" in caplog.text
    assert "LLMServiceError" in caplog.text

    assert_no_sensitive_logs(caplog)