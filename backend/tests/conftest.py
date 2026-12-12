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