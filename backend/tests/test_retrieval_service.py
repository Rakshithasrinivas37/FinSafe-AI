"""Pilot retrieval contract tests using synthetic points and a mock encoder."""
import copy
from importlib.util import find_spec
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from backend.app.services.retrieval.document_loader import RegistryValidationError
from backend.app.services.retrieval.retrieval_service import (
    LocalGuidanceRetriever,
    main,
    validate_search_settings,
    verify_index_report,
)
from backend.app.services.retrieval.vector_store import build_collection
from backend.tests.test_embedding_service import FakeEncoder, valid_embedding


def make_point(number: int) -> dict:
    source_id = f"SG-{number:03d}"
    return {
        "id": f"00000000-0000-4000-8000-{number:012d}",
        "vector": valid_embedding()["vector"],
        "payload": {
            "source_id": source_id,
            "chunk_id": f"{source_id}-0001",
            "title": f"Synthetic guidance {number}",
            "publisher": "Test only",
            "url": "https://example.invalid/test",
            "topics": ["test"],
            "jurisdiction": "Singapore",
            "content_mode": "summary",
            "text": f"Test guidance {number}.",
        },
    }


class TestRetrievalService(TestCase):
    def setUp(self):
        self.points = [make_point(1), make_point(2)]
        self.encoder = FakeEncoder()
        self.client = Mock()
        self.index = {"collection_name": "test_collection"}
        self.retriever = LocalGuidanceRetriever(
            self.client, self.encoder, self.index, self.points,
        )

    def hit(self, point_number=0, score=0.8):
        point = self.points[point_number]
        return SimpleNamespace(
            id=point["id"], score=score, payload=copy.deepcopy(point["payload"]),
        )

    def test_ranked_results_include_verified_citations(self):
        with patch.object(self.retriever, "_query_points", return_value=[
            self.hit(1, 0.5), self.hit(0, 0.9),
        ]) as query:
            result = self.retriever.retrieve("Synthetic test", "Singapore", top_k=3)
        query.assert_called_once_with(valid_embedding()["vector"], "Singapore", 2, None)
        self.assertEqual(self.encoder.inputs, ["Synthetic test"])
        self.assertEqual(result["status"], "ranked_candidates")
        self.assertEqual(result["retrieval_count"], 2)
        self.assertEqual(result["results"][0]["source_id"], "SG-001")
        self.assertEqual(result["results"][0]["url"], self.points[0]["payload"]["url"])
        self.assertFalse(result["relevance_threshold_calibrated"])
        self.assertFalse(result["deployment_approved"])
        self.assertNotIn("query", result)

    def test_unsupported_jurisdiction_never_queries(self):
        with patch.object(self.retriever, "_query_points") as query:
            result = self.retriever.retrieve("Test query", "India")
        query.assert_not_called()
        self.assertEqual(self.encoder.inputs, [])
        self.assertEqual(result["status"], "unsupported_jurisdiction")
        self.assertEqual(result["results"], [])

    def test_no_match(self):
        with patch.object(self.retriever, "_query_points", return_value=[]) as query:
            result = self.retriever.retrieve("Test query", "Singapore", min_score=0.9)
        query.assert_called_once_with(valid_embedding()["vector"], "Singapore", 2, 0.9)
        self.assertEqual(result["status"], "no_match")

    def test_blank_query_rejected(self):
        with self.assertRaises(RegistryValidationError):
            self.retriever.retrieve("   ", "Singapore")

    def test_invalid_search_settings(self):
        for top_k, minimum in ((0, None), (11, None), (True, None), (3, 1.1), (3, float("nan"))):
            with (
                self.subTest(top_k=top_k, minimum=minimum),
                self.assertRaises(RegistryValidationError),
            ):
                validate_search_settings(top_k, minimum)

    def test_unknown_point_rejected(self):
        hit = self.hit()
        hit.id = "unknown"
        with (
            patch.object(self.retriever, "_query_points", return_value=[hit]),
            self.assertRaises(RegistryValidationError),
        ):
            self.retriever.retrieve("Test query", "Singapore")

    def test_tampered_payload_rejected(self):
        hit = self.hit()
        hit.payload["url"] = "https://example.invalid/unknown"
        with (
            patch.object(self.retriever, "_query_points", return_value=[hit]),
            self.assertRaises(RegistryValidationError),
        ):
            self.retriever.retrieve("Test query", "Singapore")

    def test_duplicate_point_rejected(self):
        with (
            patch.object(self.retriever, "_query_points", return_value=[self.hit(), self.hit()]),
            self.assertRaises(RegistryValidationError),
        ):
            self.retriever.retrieve("Test query", "Singapore")

    def test_score_below_threshold_rejected(self):
        with (
            patch.object(self.retriever, "_query_points", return_value=[self.hit(score=0.3)]),
            self.assertRaises(RegistryValidationError),
        ):
            self.retriever.retrieve("Test query", "Singapore", min_score=0.7)

    def test_invalid_score_rejected(self):
        with (
            patch.object(self.retriever, "_query_points", return_value=[self.hit(score=float("nan"))]),
            self.assertRaises(RegistryValidationError),
        ):
            self.retriever.retrieve("Test query", "Singapore")

    def test_wrong_jurisdiction_rejected_even_if_query_returns_point(self):
        self.points[0]["payload"]["jurisdiction"] = "India"
        with (
            patch.object(self.retriever, "_query_points", return_value=[self.hit()]),
            self.assertRaises(RegistryValidationError),
        ):
            self.retriever.retrieve("Test query", "Singapore")

    def test_reference_only_rejected_even_if_query_returns_point(self):
        self.points[0]["payload"]["content_mode"] = "link_only"
        with (
            patch.object(self.retriever, "_query_points", return_value=[self.hit()]),
            self.assertRaises(RegistryValidationError),
        ):
            self.retriever.retrieve("Test query", "Singapore")

    def test_valid_index_report(self):
        report = {**self.index, "backend": "qdrant_local", "qdrant_client_version": "test"}
        verify_index_report(report, self.index, "test")

    def test_wrong_index_report_rejected(self):
        report = {**self.index, "backend": "remote", "qdrant_client_version": "test"}
        with self.assertRaises(RegistryValidationError):
            verify_index_report(report, self.index, "test")

    def test_unsupported_cli_does_not_open_index(self):
        with (
            patch("sys.argv", ["retrieval", "--query", "Synthetic query", "--jurisdiction", "India"]),
            patch("backend.app.services.retrieval.retrieval_service.open_local_retriever") as open_index,
            patch("builtins.print"),
        ):
            main()
        open_index.assert_not_called()

    @skipUnless(find_spec("qdrant_client") is not None, "Qdrant client is not installed.")
    def test_real_qdrant_query_filters_and_scores(self):
        from qdrant_client import QdrantClient

        # Deliberately include outside-scope points to test both query filters.
        other = make_point(3)
        other["payload"]["jurisdiction"] = "India"
        reference = make_point(4)
        reference["payload"]["content_mode"] = "link_only"
        points = [*self.points, other, reference]
        client = QdrantClient(":memory:")
        try:
            build_collection(client, self.index["collection_name"], points)
            retriever = LocalGuidanceRetriever(client, self.encoder, self.index, points)
            result = retriever.retrieve("Synthetic query", "Singapore", top_k=4)
            self.assertEqual(result["retrieval_count"], 2)
            self.assertEqual({item["source_id"] for item in result["results"]}, {"SG-001", "SG-002"})
        finally:
            client.close()
