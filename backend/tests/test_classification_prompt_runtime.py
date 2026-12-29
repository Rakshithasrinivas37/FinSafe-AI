"""Runtime prompt selection: real API wiring with mocked classification."""
import os
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services.message_service import (
    CLASSIFICATION_PROMPT_ENV,
    resolve_classification_prompt_version,
)
from backend.app.schemas.financial_classification import FinancialClassification

CLASSIFICATION_PATH = "backend.app.services.message_service.classify_reference_message"
DETECTOR_PATH = "backend.app.main.PromptInjectionDetector"

V3 = "v3_few_shot_reference"
V4 = "v4_multilabel_reference"


def run(status, injection):
    completed = status == "completed"
    return SimpleNamespace(
        assessment=FinancialClassification(
            classification="potentially_legitimate" if completed else "uncertain",
            risk_level="low" if completed else "unknown",
            scam_types=(), indicators=(),
            summary="Synthetic test assessment.",
            recommended_actions=("Verify independently.",),
            limitations=("Test fixture.",),
        ),
        status=status, injection_status=injection, attempts=0, latency_ms=0.0,
    )


def post(client, *, consent):
    return client.post("/api/v1/analyse/message", json={
        "message": "Synthetic test message.",
        "jurisdiction": "Singapore",
        "external_processing_consent": consent,
    })


class TestClassificationPromptRuntime(TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {
            "FINSAFE_SEMANTIC_CLASSIFICATION_ENABLED": "true",
            "FINSAFE_GROUNDED_GUIDANCE_ENABLED": "false",
            "FINSAFE_ATOMIC_GUIDANCE_ENABLED": "false",
        })
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop(CLASSIFICATION_PROMPT_ENV, None)
        detector = patch(DETECTOR_PATH)
        detector.start().return_value.is_ready = True
        self.addCleanup(detector.stop)
        dotenv = patch("backend.app.main.load_dotenv")
        dotenv.start()
        self.addCleanup(dotenv.stop)

    def request(self, status="completed", *, consent=True, injection="SAFE"):
        with (
            patch(CLASSIFICATION_PATH, return_value=run(status, injection)) as classify,
            TestClient(app) as client,
        ):
            response = post(client, consent=consent)
        self.assertEqual(response.status_code, 200)
        classify.assert_called_once()
        return response.json(), classify.call_args.kwargs

    def test_unset_defaults_to_v3(self):
        self.assertEqual(resolve_classification_prompt_version(), V3)
        _, args = self.request()
        self.assertEqual(args["prompt_version"], V3)
        self.assertTrue(args["allow_external"])

    def test_v4_explicit_opt_in(self):
        os.environ[CLASSIFICATION_PROMPT_ENV] = V4
        body, args = self.request()
        self.assertEqual(body["classification_status"], "completed")
        self.assertEqual(args["prompt_version"], V4)
        self.assertTrue(args["allow_external"])
        self.assertTrue(args["enable_prompt_injection_detection"])
        self.assertTrue(args["external_processing_consent"])

    def test_v3_explicit_rollback(self):
        os.environ[CLASSIFICATION_PROMPT_ENV] = V3
        _, args = self.request()
        self.assertEqual(args["prompt_version"], V3)

    def test_v4_no_consent(self):
        os.environ[CLASSIFICATION_PROMPT_ENV] = V4
        body, args = self.request("external_disabled", consent=False)
        self.assertEqual(body["status"], "partial")
        self.assertFalse(args["allow_external"])
        self.assertFalse(args["external_processing_consent"])
        self.assertTrue(args["enable_prompt_injection_detection"])

    def test_v4_feature_flag_disabled(self):
        os.environ[CLASSIFICATION_PROMPT_ENV] = V4
        os.environ["FINSAFE_SEMANTIC_CLASSIFICATION_ENABLED"] = "false"
        body, args = self.request("external_disabled")
        self.assertEqual(body["status"], "partial")
        self.assertFalse(args["allow_external"])

    def test_invalid_version_disables_external_processing(self):
        for invalid in ("", "v2_reference", "unsupported", "V4_MULTILABEL_REFERENCE"):
            with self.subTest(invalid=invalid):
                os.environ[CLASSIFICATION_PROMPT_ENV] = invalid
                body, args = self.request("external_disabled")
                self.assertEqual(body["status"], "partial")
                self.assertEqual(args["prompt_version"], V3)
                self.assertFalse(args["allow_external"])
                self.assertTrue(args["enable_prompt_injection_detection"])

    def test_v4_blocked_injection_still_partial(self):
        os.environ[CLASSIFICATION_PROMPT_ENV] = V4
        body, args = self.request("blocked_injection", injection="INJECTION")
        self.assertEqual(body["classification_status"], "blocked_injection")
        self.assertEqual(body["status"], "partial")
        self.assertTrue(args["enable_prompt_injection_detection"])
