"""Offline approval integrity tests against the explicitly reviewed manifest."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.app.schemas.grounded_guidance import (
    GroundedGuidance,
    GuidanceCitation,
    GuidanceRecommendation,
)
from backend.app.services.retrieval import atomic_approval_service as service
from backend.tests.test_atomic_action_catalog import context


def reviewed_context(*source_ids):
    return {**context(*source_ids), "jurisdiction": "Singapore"}


def baseline_for(ctx, manifest):
    approved = {row.source_id: row for row in manifest.sources}
    citations = []
    for source in ctx["sources"]:
        row = approved[source["source_id"]]
        citations.append(GuidanceCitation(
            source_id=row.source_id,
            chunk_id=f"{row.source_id}-fixture",
            title=row.title,
            publisher=row.publisher,
            url=row.url,
            jurisdiction=manifest.jurisdiction,
            reviewed_on="2026-12-25",
            summary=source["passage"],
            text_sha256=hashlib.sha256(source["passage"].encode()).hexdigest(),
            content_kind=row.content_kind,
        ))
    return GroundedGuidance(
        status="available",
        reason="matched_topics",
        jurisdiction="Singapore",
        routing_status="routed",
        citations=tuple(citations),
        recommendations=tuple(GuidanceRecommendation(
            recommendation_id=f"{citation.source_id}-fixture",
            text="Baseline fixture only.",
            source_id=citation.source_id,
        ) for citation in citations),
        limitations=("Offline fixture.",),
    )


class TestAtomicApprovalService(unittest.TestCase):
    def setUp(self):
        self.manifest = service.load_approval_manifest()
        self.data = self.manifest.model_dump(mode="json")

    def load_temporary(self, data, *, repin=False):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            if repin:
                with patch.object(service, "EXPECTED_MANIFEST_SHA256", service.canonical_sha256(data)):
                    return service.load_approval_manifest(path)
            return service.load_approval_manifest(path)

    def test_actual_review_manifest_is_pinned(self):
        self.assertEqual(service.canonical_sha256(self.data), service.EXPECTED_MANIFEST_SHA256)
        self.assertEqual(self.manifest.summary.approved_actions, 9)
        self.assertEqual(len(self.manifest.sources), 4)
        self.assertTrue(self.manifest.review.source_review_confirmed)
        self.assertFalse(self.manifest.summary.production_approved)

    def test_whitespace_and_key_order_do_not_change_pin(self):
        self.assertEqual(self.load_temporary(self.data), self.manifest)

    def test_missing_manifest_fails_closed(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            self.assertRaisesRegex(
                service.AtomicApprovalError,
                "approval_manifest_unavailable",
            ),
        ):
            service.load_approval_manifest(Path(directory) / "absent.json")

    def test_changed_source_url_or_approval_status_breaks_pin(self):
        self.data["sources"][0]["url"] = "https://example.invalid"
        with self.assertRaisesRegex(service.AtomicApprovalError, "approval_manifest_digest_mismatch"):
            self.load_temporary(self.data)
        self.data = self.manifest.model_dump(mode="json")
        self.data["actions"][0]["review_status"] = "rejected"
        with self.assertRaisesRegex(service.AtomicApprovalError, "approval_manifest_digest_mismatch"):
            self.load_temporary(self.data)

    def test_changed_action_text_rejected_even_if_manifest_repinned(self):
        row = self.data["actions"][0]
        row["canonical_action"] = "Open unsolicited links immediately."
        binding = {k: row[k] for k in (
            "action_id", "source_id", "source_sha256", "canonical_action", "evidence_quote",
        )}
        binding["catalog_version"] = self.data["catalog_version"]
        row["action_binding_sha256"] = service.canonical_sha256(binding)
        self.data["catalog_binding_sha256"] = service.canonical_sha256([
            item["action_binding_sha256"] for item in self.data["actions"]
        ])
        with self.assertRaisesRegex(service.AtomicApprovalError, "approval_action_binding_mismatch"):
            self.load_temporary(self.data, repin=True)

    def test_missing_duplicate_and_summary_mismatches_rejected_after_repin(self):
        for mutate, reason in (
            (lambda d: d["actions"].pop(), "missing_approval_action"),
            (lambda d: d["actions"].append(d["actions"][0]), "duplicate_approval_action"),
            (lambda d: d["summary"].update(approved_actions=8), "approval_summary_mismatch"),
        ):
            with self.subTest(reason=reason):
                data = self.manifest.model_dump(mode="json")
                mutate(data)
                with self.assertRaisesRegex(service.AtomicApprovalError, reason):
                    self.load_temporary(data, repin=True)

    def test_duplicate_json_keys_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            path.write_text('{"actions":[],"actions":[]}', encoding="utf-8")
            with self.assertRaisesRegex(service.AtomicApprovalError, "duplicate_json_key"):
                service.load_approval_manifest(path)

    def test_full_and_single_source_approved_actions(self):
        for ctx, count in ((reviewed_context(), 9), (reviewed_context("SG-002"), 2)):
            with self.subTest(count=count):
                baseline = baseline_for(ctx, self.manifest)
                actions = service.resolve_approved_candidates(
                    context=ctx, baseline=baseline, manifest=self.manifest,
                )
                self.assertEqual(len(actions), count)
                self.assertTrue(all(a.action_id for a in actions))

    def test_baseline_url_tampering_and_missing_citations_rejected(self):
        ctx = reviewed_context()
        baseline = baseline_for(ctx, self.manifest)
        changed = baseline.citations[0].model_copy(update={"url": "https://example.invalid"})
        tampered = baseline.model_copy(update={"citations": (changed, *baseline.citations[1:])})
        with self.assertRaisesRegex(service.AtomicApprovalError, "approval_citation_metadata_mismatch"):
            service.resolve_approved_candidates(context=ctx, baseline=tampered, manifest=self.manifest)
        missing = baseline.model_copy(update={"citations": baseline.citations[1:]})
        with self.assertRaisesRegex(service.AtomicApprovalError, "approval_citation_coverage_mismatch"):
            service.resolve_approved_candidates(context=ctx, baseline=missing, manifest=self.manifest)

    def test_modified_source_text_rejected(self):
        ctx = reviewed_context("SG-001")
        ctx["sources"][0]["passage"] += " Unreviewed material."
        baseline = baseline_for(ctx, self.manifest)
        with self.assertRaisesRegex(service.AtomicApprovalError, "approval_context_rejected"):
            service.resolve_approved_candidates(context=ctx, baseline=baseline, manifest=self.manifest)

    def test_rejected_action_blocks_routed_set_even_with_valid_new_pin(self):
        self.data["actions"][0]["review_status"] = "rejected"
        self.data["summary"].update(approved_actions=8, rejected_actions=1)
        with patch.object(service, "EXPECTED_MANIFEST_SHA256", service.canonical_sha256(self.data)):
            manifest = self.load_temporary(self.data)
            ctx = reviewed_context("SG-001")
            baseline = baseline_for(ctx, manifest)
            with self.assertRaisesRegex(service.AtomicApprovalError, "action_not_human_approved"):
                service.resolve_approved_candidates(context=ctx, baseline=baseline, manifest=manifest)
            other = reviewed_context("SG-002")
            self.assertEqual(len(service.resolve_approved_candidates(
                context=other, baseline=baseline_for(other, manifest), manifest=manifest,
            )), 2)

    def test_foreign_jurisdiction_and_uncertain_baseline_fail_closed(self):
        ctx = reviewed_context("SG-002")
        baseline = baseline_for(ctx, self.manifest)
        for update in ({"jurisdiction": "India"}, {"status": "unavailable"}):
            with (
                self.subTest(update=update),
                self.assertRaisesRegex(
                    service.AtomicApprovalError,
                    "approval_baseline_unavailable",
                ),
            ):
                service.resolve_approved_candidates(
                    context=ctx,
                    baseline=baseline.model_copy(update=update),
                    manifest=self.manifest,
                )


if __name__ == "__main__":
    unittest.main()
