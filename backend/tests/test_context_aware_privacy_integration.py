"""Focused regression tests for the opt-in contextual privacy pathway.

Synthetic messages only. Detector results are intentionally mocked in tests
that exercise policy or offset handling. No provider calls, downloaded models,
or production configuration changes. These tests are not a privacy recall
benchmark and do not authorize enabling contextual preservation externally.
"""
import json
from dataclasses import dataclass
from unittest import TestCase
from unittest.mock import patch

from backend.app.guardrails import classification_payload_guardrail as classification
from backend.app.guardrails import reference_payload_guardrail as reference
from backend.app.schemas.redaction import DetectedSpan
from backend.app.services.privacy import redaction_service as redaction
from backend.app.services.privacy.numeric_validation import (
    NumericValidationError,
    validate_authorized_numbers,
)


def span(message: str, value: str, category: str, *, start_at: int = 0,
         url_indices: tuple[int, ...] = ()) -> DetectedSpan:
    start = message.index(value, start_at)
    return DetectedSpan(start, start + len(value), category, url_indices)


class TestContextAwarePrivacyIntegration(TestCase):
    """Test the actual screening and guardrail functions, not an evaluator."""

    def test_default_path_remains_conservative(self):
        message = "Earn SGD 400 daily."
        spans = [span(message, "SGD 400", "AMOUNT"), span(message, "400", "NUMBER")]
        with patch.object(redaction, "collect_detected_spans", return_value=spans):
            screened, payload = classification.prepare_classification_payload(message)
        self.assertEqual(screened, "Earn [AMOUNT] daily.")
        self.assertEqual(json.loads(payload), {"message": screened})

    def test_opt_in_preserves_public_amount(self):
        message = "Earn SGD 400 daily."
        spans = [span(message, "SGD 400", "AMOUNT"), span(message, "400", "NUMBER")]
        with patch.object(redaction, "collect_detected_spans", return_value=spans):
            screened, payload = classification.prepare_classification_payload(message, context_aware=True)
        self.assertEqual(screened, message)
        self.assertEqual(json.loads(payload), {"message": message})

    def test_repeated_value_uses_occurrence_not_value(self):
        message = "Earn SGD 400 daily. Your PIN is 400."
        second = message.index("400", message.index("PIN"))
        spans = [
            span(message, "SGD 400", "AMOUNT"),
            span(message, "400", "NUMBER"),
            span(message, "400", "NUMBER", start_at=second),
            span(message, "400", "CREDENTIAL", start_at=second),
        ]
        with patch.object(redaction, "collect_detected_spans", return_value=spans):
            screened, payload = classification.prepare_classification_payload(message, context_aware=True)
        self.assertEqual(screened, "Earn SGD 400 daily. Your PIN is [CREDENTIAL].")
        self.assertEqual(json.loads(payload)["message"], screened)

    def test_private_balance_and_ambiguous_number_redacted(self):
        message = "Your account balance is SGD 2500. Reference 1234."
        spans = [
            span(message, "SGD 2500", "AMOUNT"), span(message, "2500", "NUMBER"),
            span(message, "1234", "NUMBER"),
        ]
        with patch.object(redaction, "collect_detected_spans", return_value=spans):
            screened, _ = classification.prepare_classification_payload(message, context_aware=True)
        self.assertEqual(screened, "Your account balance is [AMOUNT]. Reference [REDACTED_NUMBER].")

    def test_protected_overlap_defeats_public_amount(self):
        message = "Earn SGD 400 daily."
        spans = [
            span(message, "SGD 400", "AMOUNT"), span(message, "400", "NUMBER"),
            span(message, "400", "CREDENTIAL"),
        ]
        with patch.object(redaction, "collect_detected_spans", return_value=spans):
            screened, _ = classification.prepare_classification_payload(message, context_aware=True)
        self.assertEqual(screened, "Earn [CREDENTIAL] daily.")

    def test_authorization_rebased_after_url_and_other_redaction(self):
        message = "See https://example.invalid/path. PIN is 9876. Earn SGD 400 daily."
        spans = [
            span(message, "https://example.invalid/path", "URL", url_indices=(1,)),
            span(message, "9876", "CREDENTIAL"), span(message, "9876", "NUMBER"),
            span(message, "SGD 400", "AMOUNT"), span(message, "400", "NUMBER"),
        ]
        with patch.object(redaction, "collect_detected_spans", return_value=spans):
            screened, authorized = redaction.redact_with_authorized_positions(message)
            validated, _ = classification.prepare_classification_payload(message, context_aware=True)
        self.assertEqual(screened, "See [URL]. PIN is [CREDENTIAL]. Earn SGD 400 daily.")
        self.assertEqual(validated, screened)
        self.assertEqual({i for i, c in enumerate(screened) if c.isdigit()},
                         set(range(screened.index("400"), screened.index("400") + 3)))
        self.assertTrue({i for i, c in enumerate(screened) if c.isdigit()} <= authorized)
        validate_authorized_numbers(screened, authorized)

    def test_undetected_number_not_authorized_by_repeated_value(self):
        message = "Earn SGD 400 daily. Reference 400."
        # Deliberately omit the second occurrence's detector span.
        spans = [span(message, "SGD 400", "AMOUNT"), span(message, "400", "NUMBER")]
        with patch.object(redaction, "collect_detected_spans", return_value=spans), self.assertRaises(
            classification.ClassificationPayloadError
        ):
            classification.prepare_classification_payload(message, context_aware=True)

    def test_actual_regex_detection_without_presidio(self):
        message = "Earn SGD 400 daily. Your account balance is SGD 2500."
        # Only the statistical detector is replaced; the custom detectors
        # and both the contextual resolver and outbound validation run.
        with patch.object(redaction, "detect_presidio_spans", return_value=[]):
            screened, _ = classification.prepare_classification_payload(message, context_aware=True)
        self.assertEqual(screened, "Earn SGD 400 daily. Your account balance is [AMOUNT].")

    def test_numeric_validator_rejects_partial_authorization(self):
        with self.assertRaises(NumericValidationError):
            validate_authorized_numbers("400123", frozenset({0, 1, 2}))

    def test_numeric_validator_rejects_invalid_positions(self):
        for authorization in (frozenset({-1}), frozenset({3}), frozenset({True})):
            with self.subTest(authorization=authorization), self.assertRaises(NumericValidationError):
                validate_authorized_numbers("400", authorization)

    def test_numeric_validator_rejects_normalized_unicode_numbers(self):
        for value in ("４００", "①②③", "²", "Ⅳ"):
            with self.subTest(value=value), self.assertRaises(NumericValidationError):
                validate_authorized_numbers(value, frozenset(range(len(value))))

    def test_residual_checks_still_run_with_context_aware_enabled(self):
        for value in ("https://example.invalid", "test@example.invalid", "text\u200b"):
            with self.subTest(value=value), patch.object(
                classification, "redact_with_authorized_positions", return_value=(value, frozenset())
            ), self.assertRaises(classification.ClassificationPayloadError):
                classification.prepare_classification_payload("Synthetic input", context_aware=True)

    def test_reference_guardrail_never_builds_evidence_after_screening_failure(self):
        with patch.object(
            classification, "redact_with_authorized_positions", return_value=("Unscreened 1234", frozenset())
        ), patch.object(reference, "generate_evidence_candidates") as generator, self.assertRaises(
            classification.ClassificationPayloadError
        ):
            reference.prepare_reference_payload("Synthetic input", context_aware=True)
        generator.assert_not_called()

    def test_reference_guardrail_builds_evidence_from_screened_text_only(self):
        message = "Your PIN is 400. Earn SGD 400 daily."
        second = message.index("400", message.index("Earn"))
        spans = [
            span(message, "400", "CREDENTIAL"), span(message, "400", "NUMBER"),
            span(message, "SGD 400", "AMOUNT"), span(message, "400", "NUMBER", start_at=second),
        ]

        @dataclass(frozen=True)
        class Evidence:
            text: str
            start: int
            end: int

        expected = "Your PIN is [CREDENTIAL]. Earn SGD 400 daily."
        start = expected.index("SGD 400")
        evidence = Evidence("SGD 400", start, start + len("SGD 400"))
        with patch.object(redaction, "collect_detected_spans", return_value=spans), patch.object(
            reference, "generate_evidence_candidates", return_value=[evidence]
        ) as generator:
            screened, payload = reference.prepare_reference_payload(message, context_aware=True)
        generator.assert_called_once_with(expected)
        self.assertEqual(screened, expected)
        result = json.loads(payload)
        self.assertEqual(result["message"], expected)
        self.assertEqual(result["evidence_candidates"][0]["text"], "SGD 400")
