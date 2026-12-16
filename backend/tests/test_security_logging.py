import httpx
import pytest

from backend.app.schemas.message import MessageAnalysisRequest
from backend.app.schemas.prompt_injection import PromptInjectionResult
from backend.app.services import message_service

MESSAGE = "Send your OTP immediately."

def run(detector, message=MESSAGE):
    return message_service.analyze_message(MessageAnalysisRequest(message=message, external_processing_consent=True), detector=detector)

def fallback(result, status, risk="high"):
    assert result.status == "partial"
    assert result.classification_status == status
    assert result.risk_assessment.risk_level == risk
    assert result.financial_classification.classification == "uncertain"
    assert result.financial_classification.risk_level == "unknown"

import logging

SENSITIVE_MESSAGE = "Send your OTP 654321 immediately. Visit http://bit.ly/private-path?token=secret123"

def assert_no_sensitive_logs(caplog):
    for value in (SENSITIVE_MESSAGE, "654321", "bit.ly", "private-path", "secret123", "synthetic-test-key"):
        assert value not in caplog.text

@pytest.mark.parametrize("status,score,reason", [("SAFE", .1, "no_injection_detected"), ("INJECTION", .95, "injection_detected"), ("UNKNOWN", None, "model_unavailable")])
def test_guardrail_decision_logging_is_private(caplog, mock_detector, semantic_provider, status, score, reason):
    caplog.set_level(logging.INFO)
    mock_detector.detect.return_value = PromptInjectionResult(status=status, injection_score=score, threshold=.5, reason=reason, model_version="test-model", token_count=20, latency_ms=10.)
    result = run(mock_detector, SENSITIVE_MESSAGE)
    assert f"status={status}" in caplog.text
    assert f"reason={reason}" in caplog.text
    assert "token_count=20" in caplog.text
    assert "latency_ms=10.00" in caplog.text
    if status == "SAFE":
        assert result.status == "completed"
        semantic_provider.assert_called_once()
    else:
        fallback(result, "blocked_injection")
        semantic_provider.assert_not_called()
    assert_no_sensitive_logs(caplog)

def test_classifier_exception_logging_is_private(caplog, mock_detector, semantic_provider):
    caplog.set_level(logging.INFO)
    mock_detector.detect.side_effect = RuntimeError(SENSITIVE_MESSAGE)
    fallback(run(mock_detector, SENSITIVE_MESSAGE), "guardrail_failure")
    assert "RuntimeError" in caplog.text
    semantic_provider.assert_not_called()
    assert_no_sensitive_logs(caplog)

def test_llm_exception_logging_is_private(caplog, mock_detector, semantic_provider):
    caplog.set_level(logging.INFO)
    semantic_provider.side_effect = httpx.ReadTimeout(SENSITIVE_MESSAGE + " synthetic-test-key")
    fallback(run(mock_detector, SENSITIVE_MESSAGE), "provider_failure")
    assert "reason=provider_timeout" in caplog.text
    semantic_provider.assert_called_once()
    assert_no_sensitive_logs(caplog)
