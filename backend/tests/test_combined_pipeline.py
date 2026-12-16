import json
from unittest.mock import Mock

import httpx
import pytest

from backend.app.schemas.message import MessageAnalysisRequest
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

@pytest.mark.parametrize("message,risk", [("Please contact your bank.", "low"), ("Visit http://bit.ly/sample", "medium"), (MESSAGE, "high"), ("Transfer $500 using http://bit.ly/sample", "high")])
def test_combined_pipeline(mock_detector, semantic_provider, message, risk):
    result = run(mock_detector, message)
    assert result.status == "completed"
    assert result.risk_assessment.risk_level == risk
    assert result.financial_classification.risk_level == "medium"
    assert result.analysis == result.financial_classification.summary
    semantic_provider.assert_called_once()

def test_llm_receives_prepared_evidence(mock_detector, semantic_provider):
    result = run(mock_detector, "Transfer $500 immediately. Visit http://bit.ly/sample?token=secret123")
    assert result.risk_assessment.risk_level == "high"
    payload = json.loads(semantic_provider.call_args.kwargs["json"]["messages"][1]["content"])
    for value in ("$500", "bit.ly", "secret123"):
        assert value not in json.dumps(payload)
    for candidate in payload["evidence_candidates"]:
        assert candidate["text"] == payload["message"][candidate["start"]:candidate["end"]]

def test_llm_failure_uses_fallback(mock_detector, semantic_provider):
    semantic_provider.side_effect = httpx.ReadTimeout("Synthetic timeout")
    fallback(run(mock_detector, "Visit http://bit.ly/sample"), "provider_failure", "medium")
    semantic_provider.assert_called_once()

def test_evidence_preparation_failure(mock_detector, semantic_provider, monkeypatch):
    monkeypatch.setattr(service, "prepare_reference_payload", Mock(side_effect=ValueError("Synthetic failure")))
    fallback(run(mock_detector), "screening_failure")
    semantic_provider.assert_not_called()
