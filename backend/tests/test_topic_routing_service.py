"""Tests for bounded classification-based retrieval using synthetic labels."""
import copy
from importlib.util import find_spec
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from backend.app.schemas.financial_classification import (
    FinancialClassification,
    SemanticIndicator,
)
from backend.app.services.retrieval.document_loader import RegistryValidationError
from backend.app.services.retrieval.retrieval_service import LocalGuidanceRetriever
from backend.app.services.retrieval.topic_routing_service import (
    REGISTRY_ID,
    ScopedGuidanceRetriever,
    execute_guidance_route,
    main,
    plan_guidance_route,
    retrieve_for_assessment,
    run_smoke,
    select_routed_points,
)
from backend.app.services.retrieval.vector_store import build_collection
from backend.tests.test_embedding_service import FakeEncoder
from backend.tests.test_retrieval_service import make_point


def plan(labels=(), *, jurisdiction="Singapore", status="completed", classification="likely_scam"):
    return plan_guidance_route(
        jurisdiction=jurisdiction,
        classification_status=status,
        classification=classification,
        scam_types=labels,
    )


def fixture_points():
    # Deliberately share topics with generic and link-only sources to ensure
    # exact source scope, not just matching keywords.
    topics = [
        ["phishing", "credential_request"],
        ["job_scam", "task_scam"],
        ["ecommerce_scam"],
        ["government_impersonation", "credential_request"],
        ["investment_scam"],
        ["job_scam", "investment_scam", "independent_verification"],
        ["scam_recovery"],
        ["phishing"],
    ]
    points = [make_point(i) for i in range(1, 9)]
    for point, tags in zip(points, topics, strict=True):
        point["payload"]["topics"] = tags
    points[7]["payload"]["content_mode"] = "link_only"
    return points


class TestTopicRouting(TestCase):
    def setUp(self):
        self.points = fixture_points()
        self.encoder = FakeEncoder()
        self.base = LocalGuidanceRetriever(
            Mock(), self.encoder,
            {"registry_id": REGISTRY_ID, "collection_name": "test_collection"},
            self.points,
        )

    @staticmethod
    def fake_scoped_hits(scoped, vector, jurisdiction, limit, min_score):
        return [
            SimpleNamespace(id=point["id"], score=0.8, payload=copy.deepcopy(point["payload"]))
            for point in list(scoped.points.values())[:limit]
        ]

    def test_direct_mapping(self):
        for label, expected in (
            ("job_task_scam", "SG-002"),
            ("credential_theft", "SG-001"),
            ("bank_impersonation", "SG-001"),
            ("phishing", "SG-001"),
            ("government_impersonation", "SG-004"),
            ("investment_scam", "SG-005"),
        ):
            with self.subTest(label=label):
                route = plan((label,))
                self.assertEqual(route.status, "routed")
                self.assertEqual(route.source_ids, (expected,))

    def test_deduplicates_topics_not_labels(self):
        route = plan(("credential_theft", "phishing", "bank_impersonation"))
        self.assertEqual(route.source_ids, ("SG-001",))
        self.assertEqual(len(route.mapped_scam_types), 3)

    def test_multiple_topics(self):
        route = plan(("investment_scam", "job_task_scam"))
        self.assertEqual(set(route.source_ids), {"SG-005", "SG-002"})

    def test_partial_route_exposes_unmapped_types(self):
        route = plan(("phishing", "payment_fraud"))
        self.assertEqual(route.status, "partial_route")
        self.assertEqual(route.source_ids, ("SG-001",))
        self.assertEqual(route.unmapped_scam_types, ("payment_fraud",))

    def test_no_forced_route_for_unsupported_labels(self):
        for label in (
            "payment_fraud", "other", "unknown", "delivery_parcel_scam",
            "romance_scam", "loan_scam", "lottery_prize_scam",
        ):
            with self.subTest(label=label):
                route = plan((label,))
                self.assertEqual(route.status, "no_supported_topic")
                self.assertEqual(route.source_ids, ())

    def test_no_applicable_classification(self):
        self.assertEqual(plan(classification="potentially_legitimate").status, "not_applicable")
        self.assertEqual(plan(("phishing",), classification="uncertain").status, "uncertain_classification")
        self.assertEqual(plan(("phishing",), status="external_disabled").status, "classification_unavailable")
        self.assertEqual(plan(("phishing",), status="blocked_injection").status, "classification_unavailable")

    def test_unsupported_jurisdiction(self):
        for jurisdiction in ("India", "Indonesia", "Other", None):
            with self.subTest(jurisdiction=jurisdiction):
                result = execute_guidance_route(plan(("job_task_scam",), jurisdiction=jurisdiction))
                self.assertEqual(result["status"], "unsupported_jurisdiction")
                self.assertEqual(result["results"], [])

    def test_invalid_or_conflicting_types_rejected(self):
        for labels in (("unrecognized private text",), ("unknown", "phishing"), ("phishing", "phishing")):
            with self.subTest(labels=labels), self.assertRaises(RegistryValidationError):
                plan(labels)

    def test_inconsistent_legitimate_classification_rejected(self):
        with self.assertRaises(RegistryValidationError):
            plan(("phishing",), classification="potentially_legitimate")

    def test_no_search_when_route_abstains(self):
        result = execute_guidance_route(plan(("other",)), self.base)
        self.assertEqual(result["retrieval_count"], 0)
        self.assertEqual(self.encoder.inputs, [])
        self.base.client.query_points.assert_not_called()

    def test_select_points_excludes_generic_and_link_only(self):
        route = plan(("investment_scam", "job_task_scam", "phishing"))
        points = select_routed_points(self.base, route)
        self.assertEqual({point["payload"]["source_id"] for point in points}, {"SG-001", "SG-002", "SG-005"})

    def test_rejects_missing_topic_metadata(self):
        self.points[1]["payload"]["topics"] = ["unrelated"]
        with self.assertRaises(RegistryValidationError):
            select_routed_points(self.base, plan(("job_task_scam",)))

    def test_rejects_changed_registry(self):
        self.base.index["registry_id"] = "different"
        with self.assertRaises(RegistryValidationError):
            select_routed_points(self.base, plan(("phishing",)))

    def test_rejects_multiple_chunks_for_source(self):
        additional = copy.deepcopy(self.points[0])
        additional["id"] = "another-point"
        self.base.points[additional["id"]] = additional
        with self.assertRaises(RegistryValidationError):
            select_routed_points(self.base, plan(("phishing",)))

    def test_queries_contain_only_controlled_labels(self):
        assessment = FinancialClassification(
            classification="suspicious", risk_level="medium", scam_types=("job_task_scam",),
            indicators=(SemanticIndicator(
                category="advance_fee_request",
                evidence="Synthetic evidence should never be forwarded",
                explanation="Synthetic explanation",
            ),),
            summary="Synthetic summary must not become a query",
            recommended_actions=("Synthetic action",),
            limitations=("Synthetic limitation",),
        )
        with patch.object(
            ScopedGuidanceRetriever, "_query_points", autospec=True,
            side_effect=self.fake_scoped_hits,
        ):
            result = retrieve_for_assessment(
                assessment=assessment, classification_status="completed",
                jurisdiction="Singapore", retriever=self.base,
            )
        self.assertEqual(self.encoder.inputs, [plan(("job_task_scam",)).query])
        self.assertEqual(result["authorized_source_ids"], ["SG-002"])
        self.assertEqual(result["results"][0]["source_id"], "SG-002")
        self.assertNotIn(assessment.summary, str(result))
        self.assertFalse(result["deployment_approved"])

    def test_rejects_out_of_scope_returned_point(self):
        point = self.points[5]
        hit = SimpleNamespace(id=point["id"], score=0.9, payload=point["payload"])
        with (
            patch.object(ScopedGuidanceRetriever, "_query_points", return_value=[hit]),
            self.assertRaises(RegistryValidationError),
        ):
            execute_guidance_route(plan(("job_task_scam",)), self.base)

    def test_missing_routed_result_fails_closed(self):
        with (
            patch.object(ScopedGuidanceRetriever, "_query_points", return_value=[]),
            self.assertRaises(RegistryValidationError),
        ):
            execute_guidance_route(plan(("job_task_scam",)), self.base)

    def test_all_synthetic_smoke_scenarios(self):
        with patch.object(
            ScopedGuidanceRetriever, "_query_points", autospec=True,
            side_effect=self.fake_scoped_hits,
        ):
            result = run_smoke(self.base)
        self.assertEqual(result["total"], 14)
        self.assertEqual(result["passed"], 14)
        self.assertFalse(result["live_classification_evaluated"])

    def test_cli_abstention_never_opens_database(self):
        with (
            patch("sys.argv", ["routing", "--classification", "suspicious", "--scam-type", "other"]),
            patch("backend.app.services.retrieval.topic_routing_service.open_local_retriever") as open_index,
            patch("builtins.print"),
        ):
            main()
        open_index.assert_not_called()

    @skipUnless(find_spec("qdrant_client") is not None, "Qdrant client is not installed.")
    def test_real_qdrant_metadata_filter_with_shared_topics(self):
        from qdrant_client import QdrantClient

        client = QdrantClient(":memory:")
        try:
            build_collection(client, "test_collection", self.points)
            base = LocalGuidanceRetriever(client, self.encoder, self.base.index, self.points)
            result = execute_guidance_route(plan(("job_task_scam", "phishing")), base)
            self.assertEqual({item["source_id"] for item in result["results"]}, {"SG-001", "SG-002"})
        finally:
            client.close()
