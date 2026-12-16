from unittest.mock import Mock

import pytest

from backend.app.schemas.message import MessageAnalysisRequest
from backend.app.services import message_service
from backend.app.services import reference_classification_service as reference_service


def test_message_without_urls(mock_detector):
    request = MessageAnalysisRequest(
        message="Please contact your bank."
    )

    response = message_service.analyze_message(request, detector=mock_detector)

    assert response.status == "partial"
    assert response.url_results == []


def test_message_with_url(mock_detector):
    request = MessageAnalysisRequest(
        message="Visit https://example.com"
    )

    response = message_service.analyze_message(request, detector=mock_detector)

    assert response.status == "partial"
    assert len(response.url_results) == 1

    result = response.url_results[0]

    assert result.analysis.status == "completed"
    assert result.indicators == []


def test_message_with_url_indicators(mock_detector):
    request = MessageAnalysisRequest(
        message="Visit http://bit.ly/sample"
    )

    response = message_service.analyze_message(request, detector=mock_detector)

    assert len(response.url_results) == 1

    assert {
        indicator.category
        for indicator in response.url_results[0].indicators
    } == {
        "insecure_scheme",
        "url_shortener",
    }


def test_combined_text_and_url_detection(mock_detector):
    request = MessageAnalysisRequest(
        message=(
            "Send your OTP immediately. "
            "Visit http://bit.ly/sample"
        )
    )

    response = message_service.analyze_message(request, detector=mock_detector)

    text_categories = {
        indicator.category
        for indicator in response.indicators
    }

    assert "urgency" in text_categories
    assert "sensitive_information_request" in text_categories

    assert len(response.url_results) == 1

    url_categories = {
        indicator.category
        for indicator in response.url_results[0].indicators
    }

    assert url_categories == {
        "insecure_scheme",
        "url_shortener",
    }


def test_multiple_urls_in_message(mock_detector):
    request = MessageAnalysisRequest(
        message=(
            "Visit https://example.com or "
            "http://bit.ly/sample"
        )
    )

    response = message_service.analyze_message(request, detector=mock_detector)

    assert len(response.url_results) == 2

    assert response.url_results[0].has_indicators is False
    assert response.url_results[1].has_indicators is True


def test_invalid_url_does_not_interrupt_message_analysis(mock_detector):
    request = MessageAnalysisRequest(
        message=(
            "Visit https://example.com:99999 or "
            "https://example.org"
        )
    )

    response = message_service.analyze_message(request, detector=mock_detector)

    assert response.status == "partial"
    assert len(response.url_results) == 2

    assert response.url_results[0].analysis.status == (
        "parsing_failed"
    )

    assert response.url_results[1].analysis.status == (
        "completed"
    )


def test_raw_url_results_excluded_from_serialization(mock_detector):
    request = MessageAnalysisRequest(
        message=(
            "Visit https://example.com"
            "?token=synthetic-secret"
        )
    )

    response = message_service.analyze_message(request, detector=mock_detector)

    assert len(response.url_results) == 1
    assert "url_results" not in response.model_dump()
    assert "synthetic-secret" not in response.model_dump_json()


def test_url_indicators_influence_risk_assessment(mock_detector):
    request = MessageAnalysisRequest(
        message="Visit http://bit.ly/sample"
    )

    result = message_service.analyze_message(
        request,
        detector=mock_detector
    )

    assert result.risk_assessment.risk_level == "medium"


@pytest.fixture(autouse=True)
def disable_external(monkeypatch):
    monkeypatch.setenv("FINSAFE_SEMANTIC_CLASSIFICATION_ENABLED", "false")
    post = Mock()
    monkeypatch.setattr(reference_service.httpx, "post", post)
    yield
    post.assert_not_called()
