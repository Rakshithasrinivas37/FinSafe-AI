"""Offline contract tests using the fixed pilot source summaries."""
import copy
import json
import unittest

from backend.app.services.retrieval.atomic_action_catalog import (
    AtomicCatalogError,
    AtomicDraftError,
    build_atomic_candidates,
    build_atomic_generation_payload,
    parse_atomic_draft,
    resolve_atomic_draft,
)

SOURCES = [{'passage': 'Unexpected messages and calls may impersonate trusted organisations to obtain account access '
             'or card information. Avoid opening unsolicited links or sharing authentication secrets. Check '
             'the request using contact details obtained independently from the organisation.',
  'source_id': 'SG-001'},
 {'passage': 'A remote job offering commissions for easy tasks may be fraudulent, particularly when '
             'applicants must deposit money first or use their own funds to complete assignments. Verify the '
             'employer independently and avoid transferring money to obtain a job or unlock earnings.',
  'source_id': 'SG-002'},
 {'passage': "Knowledge of a person's private details is not proof that a caller represents the government. "
             'Requests for transfers or banking information from someone claiming to be a police officer by '
             'phone or text are warning signs. Verify the identity by contacting the relevant agency '
             'independently.',
  'source_id': 'SG-004'},
 {'passage': 'Unsolicited investment pitches promising unusually high returns with minimal risk or pushing '
             'for a rapid commitment deserve scrutiny. Check regulatory status using MAS resources and '
             'independently confirm the identity of the firm and its representative. A familiar company name '
             'alone does not establish authenticity.',
  'source_id': 'SG-005'}]


def context(*source_ids):
    return {
        "sources": [copy.deepcopy(source) for source in SOURCES
                    if not source_ids or source["source_id"] in source_ids],
    }


def model_items(ctx):
    return [
        {"action_id": item.action_id, "action": item.canonical_action}
        for item in build_atomic_candidates(ctx)
    ]


def draft(items):
    return parse_atomic_draft(json.dumps({"recommendations": items}))


class TestAtomicActionCatalog(unittest.TestCase):
    def test_all_four_sources_produce_nine_stable_candidates(self):
        candidates = build_atomic_candidates(context())
        self.assertEqual(len(candidates), 9)
        self.assertEqual(len({c.action_id for c in candidates}), 9)
        for source_id, count in (("SG-001", 3), ("SG-002", 2), ("SG-004", 1), ("SG-005", 3)):
            self.assertEqual(len(build_atomic_candidates(context(source_id))), count)
        reversed_context = context()
        reversed_context["sources"].reverse()
        self.assertEqual(build_atomic_candidates(reversed_context), candidates)

    def test_all_evidence_is_exact_catalog_sentence(self):
        passages = {s["source_id"]: s["passage"] for s in SOURCES}
        for candidate in build_atomic_candidates(context()):
            passage = passages[candidate.source_id]
            # These fixed pilot passages have no internal period abbreviations.
            # Check independently that all approved quotes are whole sentences.
            sentences = tuple(piece.strip() + "." for piece in passage.split(".") if piece.strip())
            with self.subTest(action=candidate.action_id):
                self.assertIn(candidate.evidence_quote, sentences)

    def test_source_digest_changes_rejected(self):
        ctx = context("SG-002")
        ctx["sources"][0]["passage"] += " Unapproved text."
        with self.assertRaisesRegex(AtomicCatalogError, "source_digest_mismatch"):
            build_atomic_candidates(ctx)

    def test_unknown_duplicate_and_empty_sources_fail_closed(self):
        unknown = {"sources": [{"source_id": "SG-999", "passage": "Not approved."}]}
        duplicate = context("SG-001")
        duplicate["sources"] *= 2
        for ctx, reason in (
            (unknown, "unknown_source"),
            (duplicate, "duplicate_source"),
            ({"sources": []}, "no_sources"),
            ({"sources": [{"source_id": "SG-002", "passage": 12}]}, "invalid_passage"),
        ):
            with self.subTest(reason=reason), self.assertRaisesRegex(AtomicCatalogError, reason):
                build_atomic_candidates(ctx)

    def test_public_payload_does_not_copy_arbitrary_context(self):
        ctx = context("SG-002")
        ctx["raw_message"] = "PRIVATE_FIXTURE"
        ctx["url"] = "https://example.invalid/private"
        payload = build_atomic_generation_payload(ctx)
        self.assertEqual(set(payload), {"catalog_version", "candidates"})
        self.assertEqual(len(payload["candidates"]), 2)
        self.assertNotIn("PRIVATE_FIXTURE", json.dumps(payload))
        self.assertNotIn("https://example.invalid", json.dumps(payload))
        self.assertEqual(set(payload["candidates"][0]), {"action_id", "canonical_action", "evidence_quote"})

    def test_provider_cannot_supply_evidence_fragment_or_source_id(self):
        for extra in ({"evidence_quote": "Verify the employer independently"},
                      {"source_id": "SG-002"}):
            item = model_items(context("SG-002"))[0]
            item.update(extra)
            with self.subTest(extra=extra), self.assertRaisesRegex(AtomicDraftError, "draft_schema_rejected"):
                draft([item])

    def test_duplicate_json_keys_rejected(self):
        with self.assertRaisesRegex(AtomicDraftError, "duplicate_json_key"):
            parse_atomic_draft('{"recommendations":[],"recommendations":[]}')

    def test_id_coverage_enforced_and_server_binds_full_evidence(self):
        ctx = context()
        items = model_items(ctx)
        output = resolve_atomic_draft(draft(list(reversed(items))), ctx)
        self.assertEqual(len(output.recommendations), 9)
        self.assertFalse(output.semantic_validation_performed)
        self.assertFalse(output.production_approved)
        for result, candidate in zip(output.recommendations, build_atomic_candidates(ctx), strict=True):
            self.assertEqual(result.action_id, candidate.action_id)
            self.assertEqual(result.source_id, candidate.source_id)
            self.assertEqual(result.evidence_quote, candidate.evidence_quote)

    def test_duplicate_unknown_and_missing_action_ids_rejected(self):
        ctx = context("SG-002")
        items = model_items(ctx)
        for candidates, reason in (
            (items[:1], "missing_action_ids"),
            (items + [items[0]], "duplicate_action_id"),
            (items + [{"action_id": "SG-001-A01", "action": "Avoid opening unsolicited links."}],
             "unknown_action_id"),
            ([items[0], {**items[1], "action": items[0]["action"].upper()}], "duplicate_action_text"),
        ):
            with self.subTest(reason=reason), self.assertRaisesRegex(AtomicDraftError, reason):
                resolve_atomic_draft(draft(candidates), ctx)

    def test_valid_citation_does_not_prove_semantic_fidelity(self):
        ctx = context("SG-002")
        items = model_items(ctx)
        # Contrary advice is deliberately accepted as an UNVERIFIED draft.
        # A future semantic gate must withhold it.
        items[1]["action"] = "Transfer money to obtain a job."
        output = resolve_atomic_draft(draft(items), ctx)
        self.assertFalse(output.semantic_validation_performed)
        self.assertFalse(output.production_approved)


if __name__ == "__main__":
    unittest.main()
