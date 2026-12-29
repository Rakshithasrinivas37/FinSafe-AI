"""Test the real FastAPI wiring with mocked classifier/provider and local retrieval."""
import os
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.schemas.financial_classification import (
    FinancialClassification,
    SemanticIndicator,
)
from backend.app.services.retrieval.topic_routing_service import ScopedGuidanceRetriever
from backend.tests.test_guidance_runtime import OPEN_PATH, fake_base, fake_hits

CLASSIFICATION_PATH = "backend.app.services.message_service.classify_reference_message"
DETECTOR_PATH = "backend.app.main.PromptInjectionDetector"


def assessment(*, completed=True):
    return FinancialClassification(
        classification="likely_scam" if completed else "uncertain",
        risk_level="high" if completed else "unknown",
        scam_types=("job_task_scam",) if completed else ("unknown",),
        indicators=(SemanticIndicator(
            category="advance_fee_request",
            evidence="Synthetic test evidence",
            explanation="Synthetic explanation",
        ),) if completed else (),
        summary="Synthetic classification summary.",
        recommended_actions=("Synthetic model action.",),
        limitations=("Synthetic test limitation.",),
    )


def run(status="completed", injection="SAFE"):
    return SimpleNamespace(
        assessment=assessment(completed=status == "completed"),
        status=status,
        injection_status=injection,
        attempts=0,
        latency_ms=0.0,
    )


def post(client, *, consent=True, jurisdiction="Singapore"):
    return client.post("/api/v1/analyse/message", json={
        "message": "Synthetic test message.",
        "jurisdiction": jurisdiction,
        "external_processing_consent": consent,
    })


@contextmanager
def fake_open(**kwargs):
    yield fake_base()


class TestGroundedGuidanceAPI(TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {
            "FINSAFE_GROUNDED_GUIDANCE_ENABLED": "true",
            "FINSAFE_ATOMIC_GUIDANCE_ENABLED": "false",
            "FINSAFE_SEMANTIC_CLASSIFICATION_ENABLED": "true",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        })
        self.env.start()
        self.addCleanup(self.env.stop)
        detector = patch(DETECTOR_PATH)
        detector_mock = detector.start()
        detector_mock.return_value.is_ready = True
        self.addCleanup(detector.stop)

    def test_enabled_api_returns_grounded_recommendations(self):
        with (
            patch(CLASSIFICATION_PATH, return_value=run()) as classify,
            patch(OPEN_PATH, side_effect=fake_open) as open_index,
            patch.object(ScopedGuidanceRetriever, "_query_points", autospec=True, side_effect=fake_hits),
            TestClient(app) as client,
        ):
            self.assertEqual(client.get("/health").json()["components"]["grounded_guidance"], "ready")
            for _ in range(2):
                response = post(client)
                self.assertEqual(response.status_code, 200)
                body = response.json()
                self.assertEqual(body["status"], "completed")
                self.assertEqual(body["classification_status"], "completed")
                self.assertEqual(body["analysis"], "Synthetic classification summary.")
                guidance = body["grounded_guidance"]
                self.assertEqual(guidance["status"], "available")
                self.assertEqual(guidance["citations"][0]["source_id"], "SG-002")
                self.assertEqual(guidance["recommendations"][0]["source_id"], "SG-002")
                self.assertNotIn("Synthetic model action", str(guidance))
                self.assertNotIn("url_results", body)
            self.assertEqual(classify.call_count, 2)
            self.assertTrue(classify.call_args.kwargs["allow_external"])
            open_index.assert_called_once()

    def test_disabled_feature_preserves_analysis_without_loading_index(self):
        with (
            patch.dict(os.environ, {"FINSAFE_GROUNDED_GUIDANCE_ENABLED": "false"}),
            patch(CLASSIFICATION_PATH, return_value=run()),
            patch(OPEN_PATH) as open_index,
            TestClient(app) as client,
        ):
            response = post(client)
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["status"], "completed")
            self.assertIsNone(response.json()["grounded_guidance"])
            self.assertEqual(client.get("/health").json()["components"]["grounded_guidance"], "disabled")
            open_index.assert_not_called()

    def test_blocked_injection_preserves_partial_analysis(self):
        with (
            patch(CLASSIFICATION_PATH, return_value=run("blocked_injection", "INJECTION")),
            patch(OPEN_PATH, side_effect=fake_open),
            patch.object(ScopedGuidanceRetriever, "_query_points") as query,
            TestClient(app) as client,
        ):
            response = post(client)
            self.assertEqual(response.status_code, 200)
            body = response.json()
            self.assertEqual(body["status"], "partial")
            self.assertEqual(body["classification_status"], "blocked_injection")
            self.assertEqual(body["grounded_guidance"]["reason"], "classification_unavailable")
            self.assertEqual(body["grounded_guidance"]["citations"], [])
            query.assert_not_called()

    def test_no_consent_never_routes_even_with_mocked_completed_classifier(self):
        with (
            patch(CLASSIFICATION_PATH, return_value=run()) as classify,
            patch(OPEN_PATH, side_effect=fake_open),
            patch.object(ScopedGuidanceRetriever, "_query_points") as query,
            TestClient(app) as client,
        ):
            response = post(client, consent=False)
            self.assertEqual(response.status_code, 200)
            self.assertFalse(classify.call_args.kwargs["allow_external"])
            self.assertFalse(classify.call_args.kwargs["external_processing_consent"])
            self.assertEqual(response.json()["grounded_guidance"]["reason"], "classification_unavailable")
            query.assert_not_called()

    def test_failed_index_startup_does_not_break_api(self):
        with (
            patch(CLASSIFICATION_PATH, return_value=run()),
            patch(OPEN_PATH, side_effect=RuntimeError("Synthetic failed initialization")),
            TestClient(app) as client,
        ):
            response = post(client)
            self.assertEqual(response.status_code, 200)
            body = response.json()
            self.assertEqual(body["status"], "completed")
            self.assertEqual(body["grounded_guidance"]["reason"], "retrieval_error")
            self.assertEqual(body["grounded_guidance"]["citations"], [])
            health = client.get("/health").json()
            self.assertEqual(health["status"], "healthy")
            self.assertEqual(health["components"]["grounded_guidance"], "unavailable")

    def test_unsupported_jurisdiction_does_not_query(self):
        with (
            patch(CLASSIFICATION_PATH, return_value=run()),
            patch(OPEN_PATH, side_effect=fake_open),
            patch.object(ScopedGuidanceRetriever, "_query_points") as query,
            TestClient(app) as client,
        ):
            response = post(client, jurisdiction="India")
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["grounded_guidance"]["reason"], "unsupported_jurisdiction")
            query.assert_not_called()
