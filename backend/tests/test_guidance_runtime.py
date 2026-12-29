"""Tests for the optional local RAG lifecycle and fail-closed routing."""
import copy
import os
import threading
from contextlib import contextmanager
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from backend.app.services.retrieval.guidance_runtime import GuidanceRuntime
from backend.app.services.retrieval.retrieval_service import LocalGuidanceRetriever
from backend.app.services.retrieval.topic_routing_service import (
    REGISTRY_ID,
    ScopedGuidanceRetriever,
)
from backend.app.services.retrieval.vector_store import build_collection
from backend.tests.test_embedding_service import FakeEncoder
from backend.tests.test_grounded_guidance_service import fixture_points

OPEN_PATH = "backend.app.services.retrieval.guidance_runtime.open_local_retriever"


def fake_base(client=None):
    return LocalGuidanceRetriever(
        client if client is not None else Mock(),
        FakeEncoder(),
        {"registry_id": REGISTRY_ID, "collection_name": "runtime_test"},
        fixture_points(),
    )


def fake_hits(scoped, vector, jurisdiction, limit, min_score):
    return [
        SimpleNamespace(id=p["id"], score=0.8, payload=copy.deepcopy(p["payload"]))
        for p in list(scoped.points.values())[:limit]
    ]


def guide(runtime, **overrides):
    params = {
        "classification": "likely_scam",
        "scam_types": ("job_task_scam",),
        "classification_status": "completed",
        "injection_status": "SAFE",
        "jurisdiction": "Singapore",
        **overrides,
    }
    return runtime.guide(**params)


class TestGuidanceRuntime(TestCase):
    def test_env_flag_disabled_by_default(self):
        with patch.dict(os.environ, {}, clear=True):
            runtime = GuidanceRuntime.from_environment()
        self.assertFalse(runtime.enabled)
        with patch.dict(os.environ, {"FINSAFE_GROUNDED_GUIDANCE_ENABLED": "true"}):
            self.assertTrue(GuidanceRuntime.from_environment().enabled)

    def test_disabled_never_opens_retriever(self):
        runtime = GuidanceRuntime(enabled=False)
        with patch(OPEN_PATH) as open_index:
            runtime.start()
            self.assertIsNone(guide(runtime))
            runtime.close()
        open_index.assert_not_called()
        self.assertEqual(runtime.status, "disabled")

    def test_start_query_and_close_share_one_dedicated_thread(self):
        threads = []
        base = fake_base()

        @contextmanager
        def open_index(**kwargs):
            threads.append(threading.get_ident())
            try:
                yield base
            finally:
                threads.append(threading.get_ident())

        def check_thread(scoped, vector, jurisdiction, limit, minimum):
            threads.append(threading.get_ident())
            return fake_hits(scoped, vector, jurisdiction, limit, minimum)

        runtime = GuidanceRuntime(enabled=True)
        with (
            patch(OPEN_PATH, side_effect=open_index) as opener,
            patch.object(ScopedGuidanceRetriever, "_query_points", autospec=True, side_effect=check_thread),
        ):
            try:
                runtime.start()
                runtime.start()  # must not reopen
                self.assertEqual(runtime.status, "ready")
                self.assertEqual(guide(runtime).status, "available")
                self.assertEqual(guide(runtime).status, "available")
            finally:
                runtime.close()
                runtime.close()  # idempotent
        opener.assert_called_once_with(threads=2)
        self.assertEqual(len(threads), 4)
        self.assertEqual(len(set(threads)), 1)
        self.assertNotEqual(threads[0], threading.get_ident())
        self.assertEqual(runtime.status, "unavailable")

    def test_blocked_or_noncompleted_never_retrieves(self):
        runtime = GuidanceRuntime(enabled=True)
        with patch("backend.app.services.retrieval.guidance_runtime.generate_guidance") as service:
            for status, injection in (
                ("completed", "INJECTION"),
                ("completed", "UNKNOWN"),
                ("external_disabled", "SAFE"),
                ("blocked_injection", "INJECTION"),
            ):
                with self.subTest(status=status, injection=injection):
                    guide(runtime, classification_status=status, injection_status=injection)
            # Each abstained route uses the no-retriever branch.
            for call in service.call_args_list:
                route = call.args[0]
                self.assertEqual(route.status, "classification_unavailable")
                self.assertEqual(route.topics, ())
                self.assertEqual(len(call.args), 1)

    def test_no_applicable_topic_needs_no_retriever(self):
        runtime = GuidanceRuntime(enabled=True)
        result = guide(runtime, scam_types=("other",))
        self.assertEqual(result.status, "unavailable")
        self.assertEqual(result.reason, "no_supported_topic")
        self.assertEqual(result.citations, ())

    def test_startup_failure_returns_unavailable_and_sanitizes_logs(self):
        runtime = GuidanceRuntime(enabled=True)
        with (
            patch(OPEN_PATH, side_effect=RuntimeError("synthetic confidential path")),
            self.assertLogs("backend.app.services.retrieval.guidance_runtime", level="WARNING") as logs,
        ):
            runtime.start()
        try:
            self.assertEqual(runtime.status, "unavailable")
            result = guide(runtime)
            self.assertEqual(result.reason, "retrieval_error")
            self.assertEqual(result.citations, ())
            self.assertNotIn("synthetic confidential path", " ".join(logs.output))
        finally:
            runtime.close()

    def test_not_started_returns_unavailable_for_supported_route(self):
        runtime = GuidanceRuntime(enabled=True)
        self.assertEqual(guide(runtime).reason, "retrieval_error")

    def test_invalid_classification_labels_fail_closed(self):
        runtime = GuidanceRuntime(enabled=True)
        with self.assertLogs("backend.app.services.retrieval.guidance_runtime", level="WARNING"):
            result = guide(runtime, scam_types=("not-a-valid-label",))
        self.assertEqual(result.reason, "validation_failed")
        self.assertEqual(result.citations, ())

    @skipUnless(find_spec("qdrant_client") is not None, "Qdrant client is not installed.")
    def test_real_local_qdrant_owned_by_runtime_and_released(self):
        from qdrant_client import QdrantClient

        with TemporaryDirectory() as folder:
            db_path = Path(folder) / "qdrant"

            @contextmanager
            def open_index(**kwargs):
                client = QdrantClient(path=str(db_path))
                try:
                    base = fake_base(client)
                    build_collection(client, "runtime_test", list(base.points.values()))
                    yield base
                finally:
                    client.close()

            runtime = GuidanceRuntime(enabled=True)
            with patch(OPEN_PATH, side_effect=open_index):
                try:
                    runtime.start()
                    self.assertEqual(runtime.status, "ready")
                    result = guide(runtime)
                    self.assertEqual(result.status, "available")
                    self.assertEqual(result.citations[0].source_id, "SG-002")
                finally:
                    runtime.close()
            # Opening the same local database again proves its lock was released.
            client = QdrantClient(path=str(db_path))
            try:
                self.assertTrue(client.collection_exists("runtime_test"))
            finally:
                client.close()
