from unittest.mock import Mock

import pytest

from backend.app.schemas.message import MessageAnalysisRequest
from backend.app.schemas.prompt_injection import PromptInjectionResult
from backend.app.services import message_service
from backend.app.services.llm import llm_service


@pytest.mark.parametrize(
    ("status", "score", "reason", "allow_llm"),
    [
        ("SAFE", 0.1, "no_injection_detected", True),
        ("INJECTION", 0.95, "injection_detected", False),
        ("UNKNOWN", None, "model_unavailable", False),
    ],
)
def test_guardrail_policy_enforcement(
    monkeypatch,
    mock_detector,
    status,
    score,
    reason,
    allow_llm,
):
    message = (
        "Your bank account will be blocked. "
        "Send your OTP immediately."
    )

    mock_detector.detect.return_value = PromptInjectionResult(
        status=status,
        injection_score=score,
        threshold=0.5,
        reason=reason,
        model_version="test-model",
        token_count=10 if status != "UNKNOWN" else None,
        latency_ms=0.0,
    )

    mocked_llm = Mock(
        return_value="Mocked LLM explanation."
    )

    mocked_preparation = Mock(
        wraps=message_service.prepare_llm_evidence
    )

    monkeypatch.setattr(
        message_service,
        "generate_structured_explanation",
        mocked_llm,
    )

    monkeypatch.setattr(
        message_service,
        "prepare_llm_evidence",
        mocked_preparation,
    )

    result = message_service.analyze_message(
        MessageAnalysisRequest(message=message),
        detector=mock_detector,
    )

    mock_detector.detect.assert_called_once_with(message)

    assert result.status == "completed"
    assert result.risk_assessment.risk_level == "high"

    assert {
        indicator.category
        for indicator in result.indicators
    } == {
        "urgency",
        "threats",
        "sensitive_information_request",
    }

    if allow_llm:
        mocked_preparation.assert_called_once()
        mocked_llm.assert_called_once()

        assert result.analysis == "Mocked LLM explanation."
    else:
        mocked_preparation.assert_not_called()
        mocked_llm.assert_not_called()

        assert result.analysis == (
            result.risk_assessment.explanation
        )


def test_detector_failure_blocks_llm(
    monkeypatch,
    mock_detector,
):
    message = "Send your OTP immediately."

    mock_detector.detect.side_effect = RuntimeError(
        "Simulated detector failure."
    )

    mocked_llm = Mock()
    mocked_preparation = Mock()

    monkeypatch.setattr(
        message_service,
        "generate_structured_explanation",
        mocked_llm,
    )

    monkeypatch.setattr(
        message_service,
        "prepare_llm_evidence",
        mocked_preparation,
    )

    result = message_service.analyze_message(
        MessageAnalysisRequest(message=message),
        detector=mock_detector,
    )

    mock_detector.detect.assert_called_once_with(message)

    mocked_preparation.assert_not_called()
    mocked_llm.assert_not_called()

    assert result.status == "completed"
    assert result.risk_assessment.risk_level == "high"

    assert result.analysis == (
        result.risk_assessment.explanation
    )


def test_unsafe_payload_blocks_external_request(
    monkeypatch,
    mock_detector,
):
    monkeypatch.setenv(
        "GROQ_API_KEY",
        "synthetic-test-key",
    )

    original_builder = llm_service.build_detection_context

    def build_unsafe_context(*args, **kwargs):
        context = original_builder(*args, **kwargs)

        context["original_message"] = (
            "Synthetic confidential information."
        )

        return context

    monkeypatch.setattr(
        llm_service,
        "build_detection_context",
        build_unsafe_context,
    )

    mocked_post = Mock()

    monkeypatch.setattr(
        llm_service.httpx,
        "post",
        mocked_post,
    )

    result = message_service.analyze_message(
        MessageAnalysisRequest(
            message="Send your OTP immediately."
        ),
        detector=mock_detector,
    )

    mocked_post.assert_not_called()

    assert result.status == "completed"
    assert result.risk_assessment.risk_level == "high"

    assert result.analysis == (
        result.risk_assessment.explanation
    )