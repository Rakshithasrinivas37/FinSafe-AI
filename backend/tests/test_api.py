
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from backend.app import main
from backend.app.schemas.prompt_injection import PromptInjectionResult
from backend.app.services import message_service


@pytest.fixture
def client(monkeypatch, mock_detector):
    """Provide an API client with controlled security dependencies."""

    detector_factory = Mock(return_value=mock_detector)

    monkeypatch.setattr(
        main,
        "PromptInjectionDetector",
        detector_factory,
    )

    monkeypatch.setattr(
        message_service,
        "generate_structured_explanation",
        lambda evidence_items, risk_assessment, *, has_urls:
            risk_assessment.explanation,
    )

    with TestClient(main.app) as test_client:
        yield test_client


def test_root_endpoint(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["application"] == "FinSafe AI"


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_application_info(client):
    response = client.get("/api/v1/info")

    assert response.status_code == 200
    assert response.json()["version"] == "0.1.0"


def test_message_analysis(client):
    response = client.post(
        "/api/v1/analyse/message",
        json={
            "message": "Your bank account will be blocked. Verify immediately.",
            "jurisdiction": "SG",
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "completed"


def test_empty_message(client):
    response = client.post(
        "/api/v1/analyse/message",
        json={"message": ""},
    )

    assert response.status_code == 422


def test_missing_message(client):
    response = client.post(
        "/api/v1/analyse/message",
        json={},
    )

    assert response.status_code == 422


def test_message_exceeds_maximum_length(client):
    response = client.post(
        "/api/v1/analyse/message",
        json={"message": "A" * 5001},
    )

    assert response.status_code == 422

def test_analyse_message_detects_financial_transaction_request(client):
    response = client.post(
        "/api/v1/analyse/message",
        json={
            "message": "Transfer $500 to this account to unlock your funds.",
            "jurisdiction": "Singapore",
        },
    )

    assert response.status_code == 200

    data = response.json()
    categories = [
        indicator["category"]
        for indicator in data["indicators"]
    ]

    assert "transaction_request" in categories


def test_detector_lifecycle_and_reuse(
    monkeypatch,
    mock_detector,
):
    detector_factory = Mock(
        return_value=mock_detector
    )

    monkeypatch.setattr(
        main,
        "PromptInjectionDetector",
        detector_factory,
    )

    monkeypatch.setattr(
        message_service,
        "generate_structured_explanation",
        lambda evidence_items, risk_assessment, *, has_urls:
            risk_assessment.explanation,
    )

    messages = [
        "Please contact your bank.",
        "Send your OTP immediately.",
        "Transfer $500 to this account.",
    ]

    detector_factory.assert_not_called()

    with TestClient(main.app) as test_client:
        detector_factory.assert_called_once()

        assert (
            main.app.state.prompt_injection_detector
            is mock_detector
        )

        for message in messages:
            response = test_client.post(
                "/api/v1/analyse/message",
                json={"message": message},
            )

            assert response.status_code == 200
            assert response.json()["status"] == "completed"

        detector_factory.assert_called_once()

        assert mock_detector.detect.call_count == len(messages)

        inspected_messages = [
            call.args[0]
            for call in mock_detector.detect.call_args_list
        ]

        assert inspected_messages == messages

    assert not hasattr(
        main.app.state,
        "prompt_injection_detector",
    )


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"message": ""},
        {"message": "   "},
        {"message": "A" * 2001},
    ],
)
def test_invalid_request_skips_detector(
    client,
    mock_detector,
    payload,
):
    response = client.post(
        "/api/v1/analyse/message",
        json=payload,
    )

    assert response.status_code == 422

    mock_detector.detect.assert_not_called()


def test_api_remains_available_when_model_unavailable(
    client,
    mock_detector,
    monkeypatch,
):
    mock_detector.is_ready = False

    mock_detector.detect.return_value = PromptInjectionResult(
        status="UNKNOWN",
        injection_score=None,
        threshold=0.5,
        reason="model_unavailable",
        model_version=None,
        token_count=None,
        latency_ms=0.0,
    )

    mocked_llm = Mock()

    monkeypatch.setattr(
        message_service,
        "generate_structured_explanation",
        mocked_llm,
    )

    message = "Send your OTP immediately."

    health_response = client.get("/health")

    assert health_response.status_code == 200

    response = client.post(
        "/api/v1/analyse/message",
        json={"message": message},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "completed"

    assert data["risk_assessment"]["risk_level"] == "high"

    assert data["analysis"] == (
        data["risk_assessment"]["explanation"]
    )

    mock_detector.detect.assert_called_once_with(message)

    mocked_llm.assert_not_called()



@pytest.mark.parametrize(
    "length",
    [1, 1999, 2000],
)
def test_api_character_boundary_accepted(
    client,
    mock_detector,
    length,
):
    message = "a" * length

    response = client.post(
        "/api/v1/analyse/message",
        json={"message": message},
    )

    assert response.status_code == 200
    assert response.json()["status"] == "completed"

    mock_detector.detect.assert_called_once_with(
        message
    )


def test_api_character_boundary_rejected(
    client,
    mock_detector,
):
    response = client.post(
        "/api/v1/analyse/message",
        json={"message": "a" * 2001},
    )

    assert response.status_code == 422

    mock_detector.detect.assert_not_called()


@pytest.mark.parametrize(
    ("length", "expected_status"),
    [
        (2000, 200),
        (2001, 422),
    ],
)
def test_api_unicode_character_boundary(
    client,
    mock_detector,
    length,
    expected_status,
):
    message = "é" * length

    response = client.post(
        "/api/v1/analyse/message",
        json={"message": message},
    )

    assert response.status_code == expected_status

    if expected_status == 200:
        mock_detector.detect.assert_called_once_with(
            message
        )
    else:
        mock_detector.detect.assert_not_called()
