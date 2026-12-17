import json

import pytest

from backend.app.guardrails import classification_payload_guardrail as guard
from backend.app.schemas.message import MessageAnalysisRequest
from backend.app.schemas.prompt_injection import PromptInjectionResult
from backend.app.services import message_service
from backend.app.services import reference_classification_service as service

MESSAGE = "Send your OTP immediately."

def run(detector, message=MESSAGE):
    return message_service.analyze_message(MessageAnalysisRequest(message=message, external_processing_consent=True), detector=detector)

def fallback(result, status, risk="high"):
    assert result.status == "partial"
    assert result.classification_status == status
    assert result.risk_assessment.risk_level == risk
    assert result.financial_classification.classification == "uncertain"
    assert result.financial_classification.risk_level == "unknown"

@pytest.mark.parametrize("status,score,reason", [("SAFE", .1, "no_injection_detected"), ("INJECTION", .95, "injection_detected"), ("UNKNOWN", None, "model_unavailable")])
def test_guardrail_policy_enforcement(mock_detector, semantic_provider, status, score, reason):
    mock_detector.detect.return_value = PromptInjectionResult(status=status, injection_score=score, threshold=.5, reason=reason, model_version="test-model", token_count=10 if status != "UNKNOWN" else None, latency_ms=0.)
    result = run(mock_detector)
    assert result.risk_assessment.risk_level == "high"
    if status == "SAFE":
        semantic_provider.assert_called_once()
        assert result.status == "completed"
    else:
        fallback(result, "blocked_injection")
        semantic_provider.assert_not_called()

def test_detector_failure_blocks_llm(mock_detector, semantic_provider):
    mock_detector.detect.side_effect = RuntimeError("Synthetic failure")
    fallback(run(mock_detector), "guardrail_failure")
    semantic_provider.assert_not_called()

def test_unsafe_payload_blocks_external_request(mock_detector, semantic_provider, monkeypatch):
    monkeypatch.setattr(guard, "redact_message", lambda message: "Private 654321")
    fallback(run(mock_detector), "screening_failure")
    semantic_provider.assert_not_called()

def test_transformed_message_does_not_repeat_detection(
    mock_detector,
    semantic_provider,
    monkeypatch,
):
    screened_message = "Send your OTP now."

    monkeypatch.setattr(
        guard,
        "redact_message",
        lambda message: screened_message,
    )

    result = run(mock_detector)

    assert result.status == "completed"
    assert result.classification_status == "completed"

    mock_detector.detect.assert_called_once_with(MESSAGE)
    semantic_provider.assert_called_once()

    outbound_payload = (
        semantic_provider.call_args.kwargs["json"]
    )

    user_payload = json.loads(
        outbound_payload["messages"][1]["content"]
    )

    assert user_payload["message"] == screened_message

def test_consent_cannot_disable_guardrail(mock_detector, semantic_provider):
    result = service.classify_reference_message(MESSAGE, detector=mock_detector, allow_external=True, external_processing_consent=True, enable_prompt_injection_detection=False)
    assert result.status == "guardrail_required"
    semantic_provider.assert_not_called()
