"""Offline schema contract tests; these do not measure semantic atomicity."""
import json
import unittest

from pydantic import ValidationError

from backend.app.schemas.generated_guidance import (
    MAX_ATOMIC_RECOMMENDATIONS,
    GeneratedGuidanceDraft,
)


def draft_json(count):
    return json.dumps({
        "recommendations": [
            {
                "action": f"Check the source independently (fixture {index}).",
                "source_id": "SG-001",
                "evidence_quote": "Check the source independently before taking action.",
            }
            for index in range(count)
        ],
    })


class TestAtomicGuidanceSchema(unittest.TestCase):
    def test_four_topic_pilot_can_fit_nine_atomic_actions(self):
        draft = GeneratedGuidanceDraft.model_validate_json(draft_json(9))
        self.assertEqual(len(draft.recommendations), 9)

    def test_maximum_and_minimum_bounds(self):
        self.assertEqual(MAX_ATOMIC_RECOMMENDATIONS, 12)
        self.assertEqual(
            len(GeneratedGuidanceDraft.model_validate_json(
                draft_json(MAX_ATOMIC_RECOMMENDATIONS)
            ).recommendations),
            MAX_ATOMIC_RECOMMENDATIONS,
        )
        for size in (0, MAX_ATOMIC_RECOMMENDATIONS + 1):
            with self.subTest(size=size), self.assertRaises(ValidationError):
                GeneratedGuidanceDraft.model_validate_json(draft_json(size))

    def test_each_action_requires_existing_citation_fields(self):
        for field in ("action", "source_id", "evidence_quote"):
            payload = json.loads(draft_json(1))
            del payload["recommendations"][0][field]
            with self.subTest(field=field), self.assertRaises(ValidationError):
                GeneratedGuidanceDraft.model_validate_json(json.dumps(payload))

    def test_extra_fields_and_non_string_action_rejected(self):
        for update in ({"url": "https://example.invalid"}, {"action": 123}):
            payload = json.loads(draft_json(1))
            payload["recommendations"][0].update(update)
            with self.subTest(update=update), self.assertRaises(ValidationError):
                GeneratedGuidanceDraft.model_validate_json(json.dumps(payload))

    def test_schema_does_not_claim_to_prove_atomicity(self):
        # A compound action can be structurally valid. Later semantic
        # evaluation must assess atomicity and entailment independently.
        payload = json.loads(draft_json(1))
        payload["recommendations"][0]["action"] = (
            "Check the source independently and contact the organisation."
        )
        draft = GeneratedGuidanceDraft.model_validate_json(json.dumps(payload))
        self.assertEqual(set(draft.model_dump()["recommendations"][0]),
                         {"action", "source_id", "evidence_quote"})


if __name__ == "__main__":
    unittest.main()
