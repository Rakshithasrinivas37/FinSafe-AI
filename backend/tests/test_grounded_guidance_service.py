"""Offline ground-truth and tampering tests for extractive guidance."""
import copy
import hashlib
from importlib.util import find_spec
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from pydantic import ValidationError

from backend.app.schemas.financial_classification import (
    FinancialClassification,
    SemanticIndicator,
)
from backend.app.schemas.grounded_guidance import GroundedGuidance
from backend.app.services.retrieval.document_loader import RegistryValidationError
from backend.app.services.retrieval.grounded_guidance_service import (
    ACTION_CATALOG,
    build_grounded_guidance,
    generate_guidance,
    guidance_for_assessment,
    main,
    run_smoke,
)
from backend.app.services.retrieval.retrieval_service import LocalGuidanceRetriever
from backend.app.services.retrieval.topic_routing_service import (
    REGISTRY_ID,
    ScopedGuidanceRetriever,
    execute_guidance_route,
    plan_guidance_route,
)
from backend.app.services.retrieval.vector_store import build_collection
from backend.tests.test_embedding_service import FakeEncoder
from backend.tests.test_retrieval_service import make_point

# Frozen four-summary fixture: independently constructed point payloads.
FIXTURES = (
    (1, "phishing", "ScamShield", "Phishing Scams",
     "https://www.scamshield.gov.sg/i-want-protection-from-scams/learn-to-recognise-scams/phishing-scams/",
     ("Unexpected messages and calls may impersonate trusted organisations to obtain account access or card information. "
     "Avoid opening unsolicited links or sharing authentication secrets. "
     "Check the request using contact details obtained independently from the organisation.")),
    (2, "job_scam", "ScamShield", "Job Scams",
     "https://www.scamshield.gov.sg/i-want-protection-from-scams/learn-to-recognise-scams/job-scams/",
     ("A remote job offering commissions for easy tasks may be fraudulent, particularly when applicants must deposit money first or use their own funds to complete assignments. "
     "Verify the employer independently and avoid transferring money to obtain a job or unlock earnings.")),
    (4, "government_impersonation", "ScamShield", "Government Officials Impersonation Scams",
     "https://www.scamshield.gov.sg/i-want-protection-from-scams/learn-to-recognise-scams/government-officials-impersonation-scams/",
     ("Knowledge of a person's private details is not proof that a caller represents the government. "
     "Requests for transfers or banking information from someone claiming to be a police officer by phone or text are warning signs. "
     "Verify the identity by contacting the relevant agency independently.")),
    (5, "investment_scam", "MoneySense", "How to spot an investment scam",
     "https://www.moneysense.gov.sg/how-to-spot-an-investment-scam/",
     ("Unsolicited investment pitches promising unusually high returns with minimal risk or pushing for a rapid commitment deserve scrutiny. "
     "Check regulatory status using MAS resources and independently confirm the identity of the firm and its representative. "
     "A familiar company name alone does not establish authenticity.")),
)


def fixture_points():
    points = []
    for number, topic, publisher, title, url, text in FIXTURES:
        point = make_point(number)
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        point["payload"].update({
            "title": title,
            "publisher": publisher,
            "url": url,
            "topics": [topic],
            "reviewed_on": "2026-12-25",
            "text": text,
            "text_sha256": digest,
            "chunk_id": f"SG-{number:03d}-0001-{digest[:12]}",
        })
        points.append(point)
    return points


def plan(labels, *, classification="likely_scam", status="completed", jurisdiction="Singapore"):
    return plan_guidance_route(
        jurisdiction=jurisdiction,
        classification_status=status,
        classification=classification,
        scam_types=labels,
    )


class TestGroundedGuidance(TestCase):
    def setUp(self):
        self.points = fixture_points()
        self.encoder = FakeEncoder()
        self.base = LocalGuidanceRetriever(
            Mock(),
            self.encoder,
            {"registry_id": REGISTRY_ID, "collection_name": "guidance_test"},
            self.points,
        )
        self.route = plan(("phishing", "job_task_scam"))

    @staticmethod
    def fake_hits(scoped, vector, jurisdiction, limit, min_score):
        return [
            SimpleNamespace(id=point["id"], score=0.8, payload=copy.deepcopy(point["payload"]))
            for point in list(scoped.points.values())[:limit]
        ]

    def retrieve(self, route):
        with patch.object(
            ScopedGuidanceRetriever, "_query_points", autospec=True, side_effect=self.fake_hits,
        ):
            return execute_guidance_route(route, self.base)

    def test_grounded_actions_and_exact_citations(self):
        result = build_grounded_guidance(self.route, self.retrieve(self.route), self.base)
        self.assertEqual(result.status, "available")
        self.assertEqual(len(result.recommendations), 3)
        self.assertEqual(len(result.citations), 2)
        citations = {item.source_id: item for item in result.citations}
        for recommendation in result.recommendations:
            citation = citations[recommendation.source_id]
            self.assertIn(recommendation.text, citation.summary)
            self.assertIn(recommendation.text, ACTION_CATALOG[recommendation.source_id][1])
            self.assertEqual(citation.reviewed_on, "2026-12-25")
            self.assertEqual(citation.content_kind, "curated_paraphrase")
        self.assertFalse(result.external_llm_called_by_service)
        self.assertFalse(result.live_source_verification_performed)

    def test_urls_copied_from_verified_payloads(self):
        result = build_grounded_guidance(self.route, self.retrieve(self.route), self.base)
        expected = {p["payload"]["source_id"]: p["payload"] for p in self.points}
        for citation in result.citations:
            self.assertEqual(citation.url, expected[citation.source_id]["url"])
            self.assertEqual(citation.text_sha256, expected[citation.source_id]["text_sha256"])

    def test_partial_coverage_preserved(self):
        route = plan(("phishing", "delivery_parcel_scam"))
        result = build_grounded_guidance(route, self.retrieve(route), self.base)
        self.assertEqual(result.status, "partial")
        self.assertEqual(result.unmapped_scam_types, ("delivery_parcel_scam",))
        self.assertEqual({citation.source_id for citation in result.citations}, {"SG-001"})

    def test_unmapped_type_has_no_guidance(self):
        result = generate_guidance(plan(("payment_fraud",)), self.base)
        self.assertEqual(result.status, "unavailable")
        self.assertEqual(result.reason, "no_supported_topic")
        self.assertEqual(result.recommendations, ())
        self.assertEqual(result.citations, ())
        self.assertEqual(self.encoder.inputs, [])
        self.base.client.query_points.assert_not_called()

    def test_blocked_and_unsupported_are_unavailable(self):
        cases = (
            (plan(("phishing",), status="blocked_injection"), "classification_unavailable"),
            (plan(("phishing",), jurisdiction="India"), "unsupported_jurisdiction"),
            (plan(("phishing",), classification="uncertain"), "uncertain_classification"),
            (plan((), classification="potentially_legitimate"), "not_applicable"),
        )
        for route, reason in cases:
            with self.subTest(reason=reason):
                result = generate_guidance(route)
                self.assertEqual(result.status, "unavailable")
                self.assertEqual(result.reason, reason)
                self.assertEqual(result.citations, ())

    def test_rejects_fabricated_or_modified_fields(self):
        fields = {
            "url": "https://www.scamshield.gov.sg/unrelated/",
            "title": "Modified title",
            "publisher": "Modified publisher",
            "chunk_id": "invented-chunk",
            "text": "Invented recommendation",
            "jurisdiction": "India",
            "topics": ["unrelated"],
        }
        original = self.retrieve(self.route)
        for key, value in fields.items():
            changed = copy.deepcopy(original)
            changed["results"][0][key] = value
            with self.subTest(field=key), self.assertRaises(RegistryValidationError):
                build_grounded_guidance(self.route, changed, self.base)

    def test_rejects_unknown_source(self):
        changed = self.retrieve(self.route)
        changed["results"][0]["source_id"] = "SG-999"
        with self.assertRaises(RegistryValidationError):
            build_grounded_guidance(self.route, changed, self.base)

    def test_rejects_known_but_unauthorized_source(self):
        changed = self.retrieve(self.route)
        changed["results"][0]["source_id"] = "SG-005"
        with self.assertRaises(RegistryValidationError):
            build_grounded_guidance(self.route, changed, self.base)

    def test_rejects_duplicate_source(self):
        changed = self.retrieve(self.route)
        changed["results"][1] = copy.deepcopy(changed["results"][0])
        with self.assertRaises(RegistryValidationError):
            build_grounded_guidance(self.route, changed, self.base)

    def test_rejects_missing_routed_source(self):
        changed = self.retrieve(self.route)
        changed["results"].pop()
        changed["retrieval_count"] = 1
        with self.assertRaises(RegistryValidationError):
            build_grounded_guidance(self.route, changed, self.base)

    def test_rejects_forged_route_metadata(self):
        changed = self.retrieve(self.route)
        changed["authorized_source_ids"].append("SG-999")
        with self.assertRaises(RegistryValidationError):
            build_grounded_guidance(self.route, changed, self.base)

    def test_rejects_nonfinite_score(self):
        changed = self.retrieve(self.route)
        changed["results"][0]["score"] = float("nan")
        with self.assertRaises(RegistryValidationError):
            build_grounded_guidance(self.route, changed, self.base)

    def test_rejects_candidates_on_abstained_route(self):
        route = plan(("other",))
        changed = execute_guidance_route(route)
        changed["results"] = self.retrieve(self.route)["results"]
        changed["retrieval_count"] = len(changed["results"])
        with self.assertRaises(RegistryValidationError):
            build_grounded_guidance(route, changed, self.base)

    def test_updated_summary_requires_action_catalog_review(self):
        payload = self.points[0]["payload"]
        payload["text"] += " Additional unreviewed context."
        payload["text_sha256"] = hashlib.sha256(payload["text"].encode()).hexdigest()
        with (
            patch.object(
                ScopedGuidanceRetriever, "_query_points", autospec=True, side_effect=self.fake_hits,
            ),
            self.assertLogs("backend.app.services.retrieval.grounded_guidance_service", level="WARNING"),
        ):
            result = generate_guidance(self.route, self.base)
        self.assertEqual(result.status, "unavailable")
        self.assertEqual(result.reason, "validation_failed")
        self.assertEqual(result.citations, ())
        self.assertEqual(result.recommendations, ())

    def test_unsafe_url_even_in_fixture_payload_fails(self):
        self.points[0]["payload"]["url"] = "https://example.invalid/"
        route = plan(("phishing",))
        with self.assertRaises(RegistryValidationError):
            build_grounded_guidance(route, self.retrieve(route), self.base)

    def test_unsafe_link_only_payload_fails(self):
        retrieval = self.retrieve(self.route)
        self.points[0]["payload"]["content_mode"] = "link_only"
        with self.assertRaises(RegistryValidationError):
            build_grounded_guidance(self.route, retrieval, self.base)

    def test_retrieval_failure_sanitizes_error_logs(self):
        with (
            patch(
                "backend.app.services.retrieval.grounded_guidance_service.execute_guidance_route",
                side_effect=RuntimeError("Synthetic private error details"),
            ),
            self.assertLogs("backend.app.services.retrieval.grounded_guidance_service", level="WARNING") as logs,
        ):
            result = generate_guidance(self.route, self.base)
        self.assertEqual(result.reason, "retrieval_error")
        self.assertEqual(result.citations, ())
        self.assertNotIn("Synthetic private error details", " ".join(logs.output))

    def test_schema_rejects_uncited_recommendations(self):
        guidance = build_grounded_guidance(self.route, self.retrieve(self.route), self.base)
        data = guidance.model_dump()
        data["citations"] = ()
        with self.assertRaises(ValidationError):
            GroundedGuidance.model_validate(data)

    def test_schema_rejects_guidance_marked_unavailable(self):
        guidance = build_grounded_guidance(self.route, self.retrieve(self.route), self.base)
        data = guidance.model_dump()
        data.update(status="unavailable", reason="validation_failed")
        with self.assertRaises(ValidationError):
            GroundedGuidance.model_validate(data)

    def test_assessment_text_not_forwarded_or_returned(self):
        assessment = FinancialClassification(
            classification="suspicious", risk_level="medium", scam_types=("job_task_scam",),
            indicators=(SemanticIndicator(
                category="advance_fee_request",
                evidence="Synthetic raw evidence",
                explanation="Synthetic explanation",
            ),),
            summary="Synthetic private summary",
            recommended_actions=("Synthetic model action",),
            limitations=("Synthetic LLM limitation",),
        )
        with patch.object(
            ScopedGuidanceRetriever, "_query_points", autospec=True, side_effect=self.fake_hits,
        ):
            result = guidance_for_assessment(
                assessment=assessment, classification_status="completed",
                jurisdiction="Singapore", retriever=self.base,
            )
        self.assertEqual(result.status, "available")
        self.assertEqual(self.encoder.inputs, [plan(("job_task_scam",)).query])
        self.assertNotIn("Synthetic private summary", result.model_dump_json())
        self.assertNotIn("Synthetic model action", result.model_dump_json())

    def test_all_smoke_cases(self):
        with patch.object(
            ScopedGuidanceRetriever, "_query_points", autospec=True, side_effect=self.fake_hits,
        ):
            result = run_smoke(self.base)
        self.assertEqual(result["total"], 14)
        self.assertEqual(result["passed"], 14)
        self.assertFalse(result["production_approved"])

    def test_cli_no_route_never_opens_index(self):
        with (
            patch("sys.argv", ["guidance", "--classification", "suspicious", "--scam-type", "other"]),
            patch("backend.app.services.retrieval.grounded_guidance_service.open_local_retriever") as open_index,
            patch("builtins.print"),
        ):
            main()
        open_index.assert_not_called()

    @skipUnless(find_spec("qdrant_client") is not None, "Qdrant client is not installed.")
    def test_real_qdrant_citation_round_trip(self):
        from qdrant_client import QdrantClient

        client = QdrantClient(":memory:")
        try:
            build_collection(client, "guidance_test", self.points)
            base = LocalGuidanceRetriever(client, self.encoder, self.base.index, self.points)
            result = generate_guidance(self.route, base)
            self.assertEqual(result.status, "available")
            self.assertEqual(len(result.recommendations), 3)
            self.assertEqual({citation.source_id for citation in result.citations}, {"SG-001", "SG-002"})
        finally:
            client.close()
