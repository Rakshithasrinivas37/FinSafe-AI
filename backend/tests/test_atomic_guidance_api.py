"""Opt-in atomic API integration; actual approval checks, mocked retrieval/provider."""
import os
import threading
from contextlib import contextmanager
from unittest import TestCase
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services.retrieval.atomic_approval_service import (
    AtomicApprovalError,
    load_approval_manifest,
)
from backend.app.services.retrieval.guidance_runtime import GuidanceRuntime
from backend.tests.test_atomic_approval_service import baseline_for, reviewed_context
from backend.tests.test_grounded_guidance_api import (
    CLASSIFICATION_PATH,
    DETECTOR_PATH,
    post,
    run,
)

OPEN_PATH = "backend.app.services.retrieval.guidance_runtime.open_local_retriever"
BASELINE_PATH = "backend.app.services.retrieval.guidance_runtime.generate_guidance"
STARTUP_APPROVAL_PATH = "backend.app.services.retrieval.guidance_runtime.load_approval_manifest"
REQUEST_APPROVAL_PATH = (
    "backend.app.services.retrieval.deterministic_atomic_guidance_service.load_approval_manifest"
)
ATOMIC_METHOD = "deterministic_approved_atomic_actions"


@contextmanager
def open_fixture(**kwargs):
    yield object()


class TestAtomicGuidanceAPI(TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {
            "FINSAFE_GROUNDED_GUIDANCE_ENABLED": "true",
            "FINSAFE_ATOMIC_GUIDANCE_ENABLED": "true",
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
        self.manifest = load_approval_manifest()
        self.baseline = baseline_for(reviewed_context("SG-002"), self.manifest)

    def test_atomic_api_serializes_evidence_binding_and_approval(self):
        worker_threads = []
        request_thread = threading.get_ident()

        def generated_baseline(route, retriever):
            worker_threads.append(threading.get_ident())
            return self.baseline

        with (
            patch(CLASSIFICATION_PATH, return_value=run()) as classify,
            patch(OPEN_PATH, side_effect=open_fixture),
            patch(BASELINE_PATH, side_effect=generated_baseline) as retrieve,
            patch("httpx.post") as provider,
            TestClient(app) as client,
        ):
            health = client.get("/health").json()
            self.assertEqual(health["components"]["grounded_guidance"], "ready")
            response = post(client)
            repeated = post(client)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(repeated.status_code, 200)
        body = response.json()
        guidance = body["grounded_guidance"]
        self.assertEqual(body["status"], "completed")
        self.assertEqual(guidance["generation_method"], ATOMIC_METHOD)
        self.assertEqual(guidance["status"], "available")
        self.assertEqual(guidance["human_content_approval_verified"], True)
        self.assertFalse(guidance["production_approved"])
        self.assertFalse(guidance["external_llm_called_by_service"])
        self.assertEqual(len(guidance["approval_manifest_sha256"]), 64)
        self.assertEqual(len(guidance["recommendations"]), 2)
        expected = {a.action_id: a for a in self.manifest.actions}
        for recommendation in guidance["recommendations"]:
            approval = expected[recommendation["recommendation_id"]]
            self.assertEqual(recommendation["text"], approval.canonical_action)
            self.assertEqual(recommendation["evidence_quote"], approval.evidence_quote)
            self.assertEqual(recommendation["action_binding_sha256"], approval.action_binding_sha256)
        self.assertEqual(guidance, repeated.json()["grounded_guidance"])
        self.assertEqual(len(set(worker_threads)), 1)
        self.assertNotEqual(worker_threads[0], request_thread)
        self.assertEqual(retrieve.call_count, 2)
        self.assertEqual(classify.call_count, 2)
        provider.assert_not_called()

    def test_invalid_startup_approval_prevents_retriever_open(self):
        with (
            patch(CLASSIFICATION_PATH, return_value=run()),
            patch(STARTUP_APPROVAL_PATH, side_effect=AtomicApprovalError("synthetic")),
            patch(OPEN_PATH) as opener,
            patch(BASELINE_PATH) as retrieve,
            TestClient(app) as client,
        ):
            self.assertEqual(client.get("/health").json()["components"]["grounded_guidance"], "unavailable")
            response = post(client)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "completed")
        guidance = response.json()["grounded_guidance"]
        self.assertEqual(guidance["generation_method"], ATOMIC_METHOD)
        self.assertEqual(guidance["reason"], "validation_failed")
        self.assertEqual(guidance["recommendations"], [])
        self.assertEqual(guidance["citations"], [])
        opener.assert_not_called()
        retrieve.assert_not_called()

    def test_approval_failure_after_startup_does_not_return_compound_baseline(self):
        with (
            patch(CLASSIFICATION_PATH, return_value=run()),
            patch(OPEN_PATH, side_effect=open_fixture),
            patch(BASELINE_PATH, return_value=self.baseline),
            TestClient(app) as client,
            patch(
                REQUEST_APPROVAL_PATH,
                side_effect=AtomicApprovalError("synthetic"),
            ),
        ):
            response = post(client)
        guidance = response.json()["grounded_guidance"]
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "completed")
        self.assertEqual(guidance["generation_method"], ATOMIC_METHOD)
        self.assertEqual(guidance["reason"], "validation_failed")
        self.assertFalse(guidance["human_content_approval_verified"])
        self.assertIsNone(guidance["approval_manifest_sha256"])
        self.assertEqual(guidance["recommendations"], [])
        self.assertEqual(guidance["citations"], [])

    def test_no_consent_never_retrieves_in_atomic_mode(self):
        with (
            patch(CLASSIFICATION_PATH, return_value=run()) as classify,
            patch(OPEN_PATH, side_effect=open_fixture),
            patch(BASELINE_PATH) as retrieve,
            TestClient(app) as client,
        ):
            response = post(client, consent=False)
        self.assertEqual(response.status_code, 200)
        guidance = response.json()["grounded_guidance"]
        self.assertEqual(guidance["generation_method"], ATOMIC_METHOD)
        self.assertEqual(guidance["reason"], "classification_unavailable")
        self.assertFalse(classify.call_args.kwargs["allow_external"])
        retrieve.assert_not_called()

    def test_blocked_injection_never_retrieves_in_atomic_mode(self):
        with (
            patch(CLASSIFICATION_PATH, return_value=run("blocked_injection", "INJECTION")),
            patch(OPEN_PATH, side_effect=open_fixture),
            patch(BASELINE_PATH) as retrieve,
            TestClient(app) as client,
        ):
            response = post(client)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "partial")
        guidance = response.json()["grounded_guidance"]
        self.assertEqual(guidance["reason"], "classification_unavailable")
        self.assertEqual(guidance["recommendations"], [])
        retrieve.assert_not_called()

    def test_unsupported_jurisdiction_never_retrieves_in_atomic_mode(self):
        with (
            patch(CLASSIFICATION_PATH, return_value=run()),
            patch(OPEN_PATH, side_effect=open_fixture),
            patch(BASELINE_PATH) as retrieve,
            TestClient(app) as client,
        ):
            response = post(client, jurisdiction="India")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["grounded_guidance"]["reason"], "unsupported_jurisdiction")
        retrieve.assert_not_called()

    def test_outer_disabled_flag_prevents_atomic_initialization(self):
        with (
            patch.dict(os.environ, {"FINSAFE_GROUNDED_GUIDANCE_ENABLED": "false"}),
            patch(CLASSIFICATION_PATH, return_value=run()),
            patch(OPEN_PATH) as opener,
            patch(STARTUP_APPROVAL_PATH) as approval,
            TestClient(app) as client,
        ):
            response = post(client)
        self.assertEqual(response.status_code, 200)
        self.assertIsNone(response.json()["grounded_guidance"])
        opener.assert_not_called()
        approval.assert_not_called()

    def test_legacy_mode_remains_compatible(self):
        with (
            patch.dict(os.environ, {"FINSAFE_ATOMIC_GUIDANCE_ENABLED": "false"}),
            patch(CLASSIFICATION_PATH, return_value=run()),
            patch(OPEN_PATH, side_effect=open_fixture),
            patch(BASELINE_PATH, return_value=self.baseline),
            patch(STARTUP_APPROVAL_PATH) as approval,
            TestClient(app) as client,
        ):
            response = post(client)
        self.assertEqual(response.status_code, 200)
        guidance = response.json()["grounded_guidance"]
        self.assertEqual(guidance["generation_method"], "extractive_curated_actions")
        self.assertNotIn("human_content_approval_verified", guidance)
        self.assertNotIn("evidence_quote", guidance["recommendations"][0])
        approval.assert_not_called()

    def test_atomic_flag_opt_in(self):
        with patch.dict(os.environ, {"FINSAFE_GROUNDED_GUIDANCE_ENABLED": "true"}, clear=True):
            self.assertFalse(GuidanceRuntime.from_environment().atomic_enabled)
        with patch.dict(os.environ, {"FINSAFE_ATOMIC_GUIDANCE_ENABLED": "true"}, clear=True):
            self.assertTrue(GuidanceRuntime.from_environment().atomic_enabled)
            self.assertFalse(GuidanceRuntime.from_environment().enabled)
