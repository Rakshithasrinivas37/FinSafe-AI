
import pytest

from backend.app.schemas.message import MessageAnalysisRequest
from backend.app.services import message_service
from backend.app.services.llm.evidence_preparation_service import (
    EvidencePreparationError,
)
from backend.app.services.llm.llm_service import LLMServiceError


@pytest.fixture(autouse=True)
def mock_llm(monkeypatch):
    def fake_llm(
        evidence_items,
        risk_assessment,
        *,
        has_urls,
    ):
        return "Mocked structured explanation."

    monkeypatch.setattr(
        message_service,
        "generate_structured_explanation",
        fake_llm,
    )


@pytest.mark.parametrize(
    ("message", "expected_risk"),
    [
        ("Please contact your bank.", "low"),
        ("Visit http://bit.ly/sample", "medium"),
        ("Send your OTP immediately.", "high"),
        (
            "Transfer $500 using http://bit.ly/sample",
            "high",
        ),
    ],
)
def test_combined_pipeline(message, expected_risk, mock_detector):
    result = message_service.analyze_message(
        MessageAnalysisRequest(message=message),
        detector=mock_detector
    )

    assert result.status == "completed"
    assert result.risk_assessment.risk_level == expected_risk
    assert result.analysis == "Mocked structured explanation."


def test_llm_receives_prepared_evidence(monkeypatch, mock_detector):
    captured = {}

    def fake_llm(
        evidence_items,
        risk_assessment,
        *,
        has_urls,
    ):
        captured["evidence"] = [
            item.model_dump()
            for item in evidence_items
        ]
        captured["has_urls"] = has_urls
        captured["risk_level"] = risk_assessment.risk_level

        return "Mocked explanation."

    monkeypatch.setattr(
        message_service,
        "generate_structured_explanation",
        fake_llm,
    )

    message_service.analyze_message(
        MessageAnalysisRequest(
            message=(
                "Transfer $500 immediately. "
                "Visit http://bit.ly/sample?token=secret123"
            )
        ),
        detector=mock_detector
    )

    assert captured["has_urls"] is True
    assert captured["risk_level"] == "high"

    serialized = str(captured["evidence"])

    assert "$500" not in serialized
    assert "secret123" not in serialized
    assert "bit.ly" not in serialized

    assert {
        item["source"]
        for item in captured["evidence"]
    } == {"text", "url"}


def test_llm_failure_uses_fallback(monkeypatch, mock_detector):
    def failing_llm(*args, **kwargs):
        raise LLMServiceError("Simulated failure.")

    monkeypatch.setattr(
        message_service,
        "generate_structured_explanation",
        failing_llm,
    )

    result = message_service.analyze_message(
        MessageAnalysisRequest(
            message="Visit http://bit.ly/sample"
        ),
        detector=mock_detector
    )

    assert result.status == "completed"
    assert result.risk_assessment.risk_level == "medium"

    assert result.analysis == (
        result.risk_assessment.explanation
    )


def test_evidence_preparation_failure(monkeypatch, mock_detector):
    def failing_preparation(*args, **kwargs):
        raise EvidencePreparationError(
            "Simulated preparation failure."
        )

    def unexpected_llm(*args, **kwargs):
        pytest.fail(
            "LLM must not be called after preparation failure."
        )

    monkeypatch.setattr(
        message_service,
        "prepare_llm_evidence",
        failing_preparation,
    )

    monkeypatch.setattr(
        message_service,
        "generate_structured_explanation",
        unexpected_llm,
    )

    result = message_service.analyze_message(
        MessageAnalysisRequest(
            message="Send your OTP immediately."
        ),
        detector=mock_detector
    )

    assert result.risk_assessment.risk_level == "high"

    assert result.analysis == (
        result.risk_assessment.explanation
    )
