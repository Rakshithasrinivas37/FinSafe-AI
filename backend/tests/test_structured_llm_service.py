import json
from unittest.mock import Mock

import httpx
import pytest

from backend.app.schemas.llm_evidence import LLMEvidence
from backend.app.schemas.message import MessageAnalysisRequest
from backend.app.schemas.risk import RiskAssessment
from backend.app.services import message_service
from backend.app.services.llm import llm_service, retry_service
from backend.app.services.llm.evidence_descriptions import (
    TEXT_EVIDENCE_DESCRIPTIONS,
    URL_EVIDENCE_DESCRIPTIONS,
)
from backend.app.services.llm.llm_service import (
    LLMServiceError,
)


@pytest.fixture(autouse=True)
def configure_api_key(monkeypatch):
    monkeypatch.setenv(
        "GROQ_API_KEY",
        "test-api-key",
    )


@pytest.fixture
def evidence_items():
    return [
        LLMEvidence(
            evidence_id="E001",
            source="text",
            category="urgency",
            evidence=TEXT_EVIDENCE_DESCRIPTIONS[
                "urgency"
            ],
        ),
        LLMEvidence(
            evidence_id="E002",
            source="url",
            category="url_shortener",
            evidence=URL_EVIDENCE_DESCRIPTIONS[
                "url_shortener"
            ],
            url_index=1,
        ),
    ]


@pytest.fixture
def risk_assessment():
    return RiskAssessment(
        risk_level="medium",
        reasons=["Potential warning signs"],
        explanation="Verify the request independently.",
    )


@pytest.fixture
def valid_response():
    return {
        "summary": "Potential warning signs were detected.",
        "indicator_explanations": [
            {
                "evidence_id": "E001",
                "explanation": "Creates pressure to act.",
            },
            {
                "evidence_id": "E002",
                "explanation": "May conceal the destination.",
            },
        ],
        "recommended_actions": [
            "Verify through official channels.",
        ],
        "limitations": "Detection does not prove fraud.",
    }



def create_provider_response(
    content,
    *,
    status_code=200,
    finish_reason="stop",
):
    return httpx.Response(
        status_code=status_code,
        request=httpx.Request(
            "POST",
            llm_service.GROQ_API_URL,
        ),
        json={
            "choices": [
                {
                    "finish_reason": finish_reason,
                    "message": {
                        "content": content,
                    },
                }
            ]
        },
    )


def mock_provider_response(
    monkeypatch,
    content,
    **kwargs,
):
    response = create_provider_response(
        content,
        **kwargs,
    )

    monkeypatch.setattr(
        llm_service.httpx,
        "post",
        lambda *args, **kwargs: response,
    )



def test_successful_llm_response(
    monkeypatch,
    evidence_items,
    risk_assessment,
    valid_response,
):
    mock_provider_response(
        monkeypatch,
        json.dumps(valid_response),
    )

    result = llm_service.generate_structured_explanation(
        evidence_items,
        risk_assessment,
        has_urls=True,
    )

    assert "**Risk level:** Medium" in result
    assert "Language creating pressure" in result
    assert "Known URL shortening service" in result
    assert "Creates pressure to act" in result
    assert "May conceal the destination" in result
    assert "## Recommended actions" in result



@pytest.mark.parametrize(
    "content",
    [
        "This is not JSON",
        "{invalid_json}",
        "{}",
        "[]",
        "",
        "   ",
        None,
    ],
)
def test_invalid_llm_content(
    monkeypatch,
    evidence_items,
    risk_assessment,
    content,
):
    mock_provider_response(
        monkeypatch,
        content,
    )

    with pytest.raises(LLMServiceError):
        llm_service.generate_structured_explanation(
            evidence_items,
            risk_assessment,
            has_urls=True,
        )


@pytest.mark.parametrize(
    "evidence_ids",
    [
        [],
        ["E001"],
        ["E001", "E999"],
        ["E001", "E001"],
        ["E001", "E002", "E003"],
    ],
)
def test_invalid_evidence_references(
    monkeypatch,
    evidence_items,
    risk_assessment,
    valid_response,
    evidence_ids,
):
    valid_response["indicator_explanations"] = [
        {
            "evidence_id": evidence_id,
            "explanation": "Potential warning sign.",
        }
        for evidence_id in evidence_ids
    ]

    mock_provider_response(
        monkeypatch,
        json.dumps(valid_response),
    )

    with pytest.raises(LLMServiceError):
        llm_service.generate_structured_explanation(
            evidence_items,
            risk_assessment,
            has_urls=True,
        )


def test_unexpected_risk_level_field(
    monkeypatch,
    evidence_items,
    risk_assessment,
    valid_response,
):
    valid_response["risk_level"] = "low"

    mock_provider_response(
        monkeypatch,
        json.dumps(valid_response),
    )

    with pytest.raises(LLMServiceError):
        llm_service.generate_structured_explanation(
            evidence_items,
            risk_assessment,
            has_urls=True,
        )



@pytest.mark.parametrize(
    "status_code",
    [401, 403, 429, 500, 503],
)
def test_http_errors(
    monkeypatch,
    evidence_items,
    risk_assessment,
    status_code,
):
    mock_provider_response(
        monkeypatch,
        "",
        status_code=status_code,
    )

    with pytest.raises(LLMServiceError):
        llm_service.generate_structured_explanation(
            evidence_items,
            risk_assessment,
            has_urls=True,
        )


@pytest.mark.parametrize(
    "finish_reason",
    ["length", "content_filter", None],
)
def test_incomplete_response(
    monkeypatch,
    evidence_items,
    risk_assessment,
    valid_response,
    finish_reason,
):
    mock_provider_response(
        monkeypatch,
        json.dumps(valid_response),
        finish_reason=finish_reason,
    )

    with pytest.raises(LLMServiceError):
        llm_service.generate_structured_explanation(
            evidence_items,
            risk_assessment,
            has_urls=True,
        )


@pytest.mark.parametrize(
    "exception",
    [
        httpx.ReadTimeout("Simulated timeout"),
        httpx.ConnectError("Simulated connection failure"),
    ],
)
def test_network_failure(
    monkeypatch,
    evidence_items,
    risk_assessment,
    exception,
):
    def failing_request(*args, **kwargs):
        raise exception

    monkeypatch.setattr(
        llm_service.httpx,
        "post",
        failing_request,
    )

    with pytest.raises(LLMServiceError):
        llm_service.generate_structured_explanation(
            evidence_items,
            risk_assessment,
            has_urls=True,
        )


def test_missing_api_key(
    monkeypatch,
    evidence_items,
    risk_assessment,
):
    monkeypatch.delenv(
        "GROQ_API_KEY",
        raising=False,
    )

    def unexpected_request(*args, **kwargs):
        pytest.fail("HTTP request must not be made.")

    monkeypatch.setattr(
        llm_service.httpx,
        "post",
        unexpected_request,
    )

    with pytest.raises(
        LLMServiceError,
        match="GROQ_API_KEY",
    ):
        llm_service.generate_structured_explanation(
            evidence_items,
            risk_assessment,
            has_urls=True,
        )



def test_outgoing_payload_excludes_sensitive_data(
    monkeypatch,
    mock_detector
):
    monkeypatch.setenv("FINSAFE_SEMANTIC_CLASSIFICATION_ENABLED", "true")
    captured = {}

    def fake_post(url, *, headers, json, timeout, follow_redirects=False):
        captured["payload"] = json

        return create_provider_response(
            "Invalid response for privacy test"
        )

    monkeypatch.setattr(
        llm_service.httpx,
        "post",
        fake_post,
    )

    result = message_service.analyze_message(
        MessageAnalysisRequest(
        external_processing_consent=True,
            message=(
                "Transfer $500 immediately. "
                "Send your OTP 654321. "
                "Visit http://bit.ly/private-path"
                "?token=secret123"
            )
        ),
        detector=mock_detector
    )

    assert "payload" in captured

    serialized = json.dumps(
        captured["payload"]
    )

    forbidden_values = [
        "$500",
        "654321",
        "bit.ly",
        "private-path",
        "secret123",
    ]

    for value in forbidden_values:
        assert value not in serialized

    assert "transaction_request" in serialized
    assert "sensitive_information_request" in serialized
    assert "evidence_candidates" in serialized

    assert result.status == "partial"

    assert result.financial_classification.risk_level == "unknown"




@pytest.mark.parametrize(
    "response_data",
    [
        None,
        [],
        "Unexpected response",
        123,
        {},
        {"choices": None},
        {"choices": []},
        {"choices": "invalid"},
        {"choices": {}},
        {"choices": [None]},
        {"choices": ["invalid"]},
        {"choices": [{}]},
        {
            "choices": [
                {
                    "finish_reason": "stop",
                }
            ]
        },
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": None,
                }
            ]
        },
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": "invalid",
                }
            ]
        },
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {},
                }
            ]
        },
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": [],
                    },
                }
            ]
        },
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": {},
                    },
                }
            ]
        },
    ],
)
def test_malformed_provider_response(
    monkeypatch,
    evidence_items,
    risk_assessment,
    response_data,
):
    response = httpx.Response(
        status_code=200,
        request=httpx.Request(
            "POST",
            llm_service.GROQ_API_URL,
        ),
        content=json.dumps(response_data),
        headers={
            "Content-Type": "application/json",
        },
    )

    monkeypatch.setattr(
        llm_service.httpx,
        "post",
        lambda *args, **kwargs: response,
    )

    with pytest.raises(LLMServiceError):
        llm_service.generate_structured_explanation(
            evidence_items,
            risk_assessment,
            has_urls=True,
        )



@pytest.mark.parametrize(
    "content",
    [
        "<html>Unexpected server response</html>",
        "Service temporarily unavailable",
        "",
        "{incomplete_json",
    ],
)
def test_non_json_provider_response(
    monkeypatch,
    evidence_items,
    risk_assessment,
    content,
):
    response = httpx.Response(
        status_code=200,
        request=httpx.Request(
            "POST",
            llm_service.GROQ_API_URL,
        ),
        content=content,
    )

    monkeypatch.setattr(
        llm_service.httpx,
        "post",
        lambda *args, **kwargs: response,
    )

    with pytest.raises(LLMServiceError):
        llm_service.generate_structured_explanation(
            evidence_items,
            risk_assessment,
            has_urls=True,
        )



def test_successful_response_without_indicators(
    monkeypatch,
):
    risk_assessment = RiskAssessment(
        risk_level="low",
        reasons=[
            "No known risk indicators were detected."
        ],
        explanation=(
            "No known indicators were detected. "
            "This does not guarantee safety."
        ),
    )

    response_data = {
        "summary": "No known indicators were detected.",
        "indicator_explanations": [],
        "recommended_actions": [
            "Verify unexpected financial requests."
        ],
        "limitations": (
            "Absence of indicators does not guarantee safety."
        ),
    }

    mock_provider_response(
        monkeypatch,
        json.dumps(response_data),
    )

    result = llm_service.generate_structured_explanation(
        [],
        risk_assessment,
        has_urls=False,
    )

    assert "**Risk level:** Low" in result
    assert "## Detected warning signs" not in result
    assert "## Recommended actions" in result
    assert "does not guarantee safety" in result



def test_llm_success_after_rate_limit(
    monkeypatch,
    evidence_items,
    risk_assessment,
    valid_response,
):
    mocked_sleep = Mock()

    monkeypatch.setattr(
        retry_service,
        "sleep",
        mocked_sleep,
    )

    mocked_post = Mock(
        side_effect=[
            create_provider_response(
                "",
                status_code=429,
            ),
            create_provider_response(
                json.dumps(valid_response),
            ),
        ]
    )

    monkeypatch.setattr(
        llm_service.httpx,
        "post",
        mocked_post,
    )

    result = llm_service.generate_structured_explanation(
        evidence_items,
        risk_assessment,
        has_urls=True,
    )

    assert mocked_post.call_count == 2
    mocked_sleep.assert_called_once_with(1.0)

    assert "**Risk level:** Medium" in result
    assert "## Recommended actions" in result



def test_llm_retry_attempts_exhausted(
    monkeypatch,
    evidence_items,
    risk_assessment,
):
    mocked_sleep = Mock()

    monkeypatch.setattr(
        retry_service,
        "sleep",
        mocked_sleep,
    )

    mocked_post = Mock(
        return_value=create_provider_response(
            "",
            status_code=429,
        )
    )

    monkeypatch.setattr(
        llm_service.httpx,
        "post",
        mocked_post,
    )

    with pytest.raises(
        LLMServiceError,
        match="HTTP 429",
    ):
        llm_service.generate_structured_explanation(
            evidence_items,
            risk_assessment,
            has_urls=True,
        )

    assert mocked_post.call_count == 3
    assert mocked_sleep.call_count == 2



def test_pipeline_fallback_after_retry_exhaustion(
    monkeypatch,
    mock_detector
):
    mocked_sleep = Mock()

    monkeypatch.setattr(
        retry_service,
        "sleep",
        mocked_sleep,
    )

    mocked_post = Mock(
        return_value=create_provider_response(
            "",
            status_code=429,
        )
    )

    monkeypatch.setattr(
        llm_service.httpx,
        "post",
        mocked_post,
    )

    monkeypatch.setenv("FINSAFE_SEMANTIC_CLASSIFICATION_ENABLED", "true")
    request = MessageAnalysisRequest(
        external_processing_consent=True,
        message="Send your OTP immediately.",
        jurisdiction="Singapore",
    )

    result = message_service.analyze_message(request, detector=mock_detector)

    assert mocked_post.call_count == 3
    assert mocked_sleep.call_count == 2

    assert result.status == "partial"
    assert result.risk_assessment.risk_level == "high"

    assert result.financial_classification.risk_level == "unknown"
