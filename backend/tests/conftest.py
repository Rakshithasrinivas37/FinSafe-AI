from unittest.mock import Mock

import pytest

from backend.app.schemas.prompt_injection import PromptInjectionResult
from backend.app.services.prompt_injection_service import (
    PromptInjectionDetector,
)


@pytest.fixture
def mock_detector():
    """Provide a reusable prompt injection detector for integration tests."""

    detector = Mock(spec=PromptInjectionDetector)

    detector.is_ready = True

    detector.detect.return_value = PromptInjectionResult(
        status="SAFE",
        injection_score=0.1,
        threshold=0.5,
        reason="no_injection_detected",
        model_version="test-model",
        token_count=10,
        latency_ms=0.0,
    )

    return detector


@pytest.fixture
def semantic_provider(monkeypatch):
    import json

    import httpx

    from backend.app.services import reference_classification_service as service
    monkeypatch.setenv("FINSAFE_SEMANTIC_CLASSIFICATION_ENABLED", "true")
    monkeypatch.setenv("GROQ_API_KEY", "synthetic-test-key")
    content = {"classification": "suspicious", "risk_level": "medium", "scam_types": ["unknown"], "indicators": [{"category": "urgency", "evidence_ids": ["E001"], "explanation": "Synthetic test assessment."}], "summary": "Synthetic assessment.", "recommended_actions": ["Verify independently."], "limitations": ["Synthetic test response."]}
    post = Mock(return_value=httpx.Response(200, request=httpx.Request("POST", service.URL), json={"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(content)}}]}))
    monkeypatch.setattr(service.httpx, "post", post)
    return post
