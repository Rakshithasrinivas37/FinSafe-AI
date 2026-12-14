
from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services.prompt_injection_service import (
    PromptInjectionDetector,
)


@pytest.fixture
def detector():
    instance = Mock(spec=PromptInjectionDetector)
    instance.is_ready = True

    return instance


def test_detector_initialized_once(detector):
    with patch(
        "backend.app.main.PromptInjectionDetector",
        return_value=detector,
    ) as constructor, TestClient(app) as client:
        assert (
            app.state.prompt_injection_detector
            is detector
        )

        for _ in range(3):
            response = client.get("/health")
            assert response.status_code == 200

        constructor.assert_called_once_with()


def test_detector_removed_on_shutdown(detector):
    with patch(
        "backend.app.main.PromptInjectionDetector",
        return_value=detector,
    ):
        with TestClient(app):
            assert hasattr(
                app.state,
                "prompt_injection_detector",
            )

        assert not hasattr(
            app.state,
            "prompt_injection_detector",
        )


@pytest.mark.parametrize(
    ("is_ready", "expected_status", "component_status"),
    [
        (True, "healthy", "ready"),
        (False, "degraded", "unavailable"),
    ],
)
def test_health_reports_detector_readiness(
    detector,
    is_ready,
    expected_status,
    component_status,
):
    detector.is_ready = is_ready

    with patch(
        "backend.app.main.PromptInjectionDetector",
        return_value=detector,
    ), TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["application"] == "FinSafe AI"
    assert data["status"] == expected_status

    assert (
        data["components"]["prompt_injection_detector"]
        == component_status
    )


def test_detector_reinitialized_on_new_lifespan():
    first_detector = Mock(spec=PromptInjectionDetector)
    second_detector = Mock(spec=PromptInjectionDetector)

    first_detector.is_ready = True
    second_detector.is_ready = True

    with patch(
        "backend.app.main.PromptInjectionDetector",
        side_effect=[
            first_detector,
            second_detector,
        ],
    ) as constructor:

        with TestClient(app):
            assert (
                app.state.prompt_injection_detector
                is first_detector
            )

        with TestClient(app):
            assert (
                app.state.prompt_injection_detector
                is second_detector
            )

        assert constructor.call_count == 2
