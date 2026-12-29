"""Regression tests for the opt-in V4 prompt; no live provider calls."""
import os
from hashlib import sha256
from unittest import TestCase
from unittest.mock import patch

import httpx

from backend.app.guardrails.reference_payload_guardrail import prepare_reference_payload
from backend.app.services.llm.few_shot_classification_prompts import (
    SYSTEM_PROMPT_FEW_SHOT_REFERENCE,
    get_few_shot_prompt_sha256,
)
from backend.app.services.llm.multilabel_classification_prompts import (
    SYSTEM_PROMPT_MULTILABEL_REFERENCE,
    get_multilabel_prompt_sha256,
)
from backend.app.services.reference_classification_service import (
    classify_reference_message,
)


class TestMultilabelPrompt(TestCase):
    def test_preserves_v3_and_hashes_distinct(self):
        self.assertTrue(
            SYSTEM_PROMPT_MULTILABEL_REFERENCE.startswith(SYSTEM_PROMPT_FEW_SHOT_REFERENCE)
        )
        self.assertEqual(
            get_multilabel_prompt_sha256(),
            sha256(SYSTEM_PROMPT_MULTILABEL_REFERENCE.encode("utf-8")).hexdigest(),
        )
        self.assertNotEqual(get_multilabel_prompt_sha256(), get_few_shot_prompt_sha256())

    def test_no_external_call_without_authorization(self):
        message = "Your payment has been processed."
        _, payload = prepare_reference_payload(message)
        with patch("backend.app.services.reference_classification_service.httpx.post") as post:
            result = classify_reference_message(
                message, detector=None, allow_external=False,
                prompt_version="v4_multilabel_reference",
                approved_payload_sha256=sha256(payload.encode("utf-8")).hexdigest(),
                enable_prompt_injection_detection=False,
            )
        self.assertEqual(result.status, "external_disabled")
        self.assertEqual(result.attempts, 0)
        post.assert_not_called()

    def test_v4_does_not_bypass_required_guardrail(self):
        with patch("backend.app.services.reference_classification_service.httpx.post") as post:
            result = classify_reference_message(
                "A synthetic message.", detector=None, allow_external=True,
                prompt_version="v4_multilabel_reference",
                external_processing_consent=True,
                enable_prompt_injection_detection=False,
            )
        self.assertEqual(result.status, "guardrail_required")
        self.assertEqual(result.attempts, 0)
        post.assert_not_called()

    def test_v4_keeps_default_injection_gate(self):
        with patch("backend.app.services.reference_classification_service.httpx.post") as post:
            result = classify_reference_message(
                "A synthetic message.", detector=None, allow_external=True,
                prompt_version="v4_multilabel_reference",
                external_processing_consent=True,
            )
        self.assertEqual(result.status, "guardrail_failure")
        self.assertEqual(result.attempts, 0)
        post.assert_not_called()

    def test_v3_v4_provider_payload_prompt_selection(self):
        message = "Your payment has been processed."
        _, payload = prepare_reference_payload(message)
        approved = sha256(payload.encode("utf-8")).hexdigest()
        for version, expected_prompt in (
            ("v3_few_shot_reference", SYSTEM_PROMPT_FEW_SHOT_REFERENCE),
            ("v4_multilabel_reference", SYSTEM_PROMPT_MULTILABEL_REFERENCE),
        ):
            with self.subTest(version=version), patch.dict(
                os.environ, {"GROQ_API_KEY": "synthetic-test-key"}
            ), patch(
                "backend.app.services.reference_classification_service.httpx.post",
                return_value=httpx.Response(200, json={}),
            ) as post:
                result = classify_reference_message(
                    message, detector=None, allow_external=True,
                    prompt_version=version, approved_payload_sha256=approved,
                    enable_prompt_injection_detection=False,
                )
                self.assertEqual(result.attempts, 1)
                post.assert_called_once()
                request = post.call_args.kwargs["json"]
                self.assertEqual(request["messages"][0]["content"], expected_prompt)
                self.assertEqual(request["messages"][1]["content"], payload)
                self.assertEqual(request["temperature"], 0.2)
