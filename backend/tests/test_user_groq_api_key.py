"""Request-scoped provider credentials; no real external calls."""
import os
from concurrent.futures import ThreadPoolExecutor
from unittest import TestCase
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.schemas.prompt_injection import PromptInjectionResult

SERVICE = "backend.app.services.reference_classification_service"
PATH = "/api/v1/analyse/message"
SERVER_KEY = "synthetic-server-only-key"
USER_A = "synthetic-user-a"
USER_B = "synthetic-user-b"


class TestUserGroqAPIKey(TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {
            "FINSAFE_SEMANTIC_CLASSIFICATION_ENABLED": "true",
            "FINSAFE_CLASSIFICATION_PROMPT_VERSION": "v4_multilabel_reference",
            "FINSAFE_GROUNDED_GUIDANCE_ENABLED": "false",
            "FINSAFE_ATOMIC_GUIDANCE_ENABLED": "false",
            "GROQ_API_KEY": SERVER_KEY,
        })
        env.start()
        self.addCleanup(env.stop)
        detector = patch("backend.app.main.PromptInjectionDetector")
        mock = detector.start().return_value
        mock.is_ready = True
        mock.detect.return_value = PromptInjectionResult(
            status="SAFE",
            injection_score=0.01,
            threshold=0.5,
            reason="no_injection_detected",
            model_version="synthetic-test-model",
            token_count=8,
            latency_ms=1.0,
        )
        self.addCleanup(detector.stop)
        privacy = patch(
            f"{SERVICE}.prepare_reference_payload",
            return_value=("Synthetic screened message.", "Synthetic screened message."),
        )
        privacy.start()
        self.addCleanup(privacy.stop)
        retry = patch(f"{SERVICE}.execute_with_retry", side_effect=lambda request: request())
        retry.start()
        self.addCleanup(retry.stop)
        provider = patch(f"{SERVICE}.httpx.post",
                         side_effect=self.reject_request)
        self.provider = provider.start()
        self.addCleanup(provider.stop)

    @staticmethod
    def reject_request(url, **kwargs):
        # Simulate a provider error containing credential-like text. The API
        # must not return or log the raw upstream error.
        return httpx.Response(
            401,
            request=httpx.Request("POST", url),
            json={"error": kwargs["headers"]["Authorization"]},
        )

    def post(self, client, *, consent=True, headers=None):
        response = client.post(PATH, json={
            "message": "Your bank account will be suspended. Share your OTP immediately.",
            "jurisdiction": "Singapore",
            "external_processing_consent": consent,
        }, headers=headers)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "partial")
        for key in (SERVER_KEY, USER_A, USER_B):
            self.assertNotIn(key, response.text)
        return response.json()

    def test_missing_key_never_falls_back_to_environment(self):
        with TestClient(app) as client:
            body = self.post(client)
        self.assertEqual(body["classification_status"], "missing_api_key")
        self.provider.assert_not_called()

    def test_malformed_or_duplicate_headers_never_use_environment_key(self):
        with TestClient(app) as client:
            for headers in (
                {"Authorization": "Basic synthetic-user-a"},
                {"Authorization": "Bearer "},
                {"Authorization": "Bearer two words"},
                [("Authorization", f"Bearer {USER_A}"),
                 ("Authorization", f"Bearer {USER_B}")],
            ):
                with self.subTest(headers=headers):
                    body = self.post(client, headers=headers)
                    self.assertEqual(body["classification_status"], "missing_api_key")
        self.provider.assert_not_called()

    def test_no_consent_does_not_send_key_or_message(self):
        with TestClient(app) as client:
            body = self.post(
                client, consent=False, headers={"Authorization": f"Bearer {USER_A}"},
            )
        self.assertEqual(body["classification_status"], "external_disabled")
        self.provider.assert_not_called()

    def test_distinct_user_keys_and_no_credential_leak(self):
        with (
            TestClient(app) as client,
            self.assertLogs(SERVICE, level="INFO") as logs,
        ):
            for key in (USER_A, USER_B):
                body = self.post(client, headers={"Authorization": f"Bearer {key}"})
                self.assertEqual(body["classification_status"], "provider_failure")
            self.assertEqual(self.post(client)["classification_status"], "missing_api_key")
        self.assertEqual(self.provider.call_count, 2)
        for call, key in zip(self.provider.call_args_list, (USER_A, USER_B), strict=True):
            kwargs = call.kwargs
            self.assertEqual(kwargs["headers"]["Authorization"], f"Bearer {key}")
            self.assertFalse(kwargs["follow_redirects"])
            for secret in (SERVER_KEY, USER_A, USER_B):
                self.assertNotIn(secret, str(kwargs["json"]))
        for secret in (SERVER_KEY, USER_A, USER_B):
            self.assertNotIn(secret, "\n".join(logs.output))
        self.assertEqual(os.environ["GROQ_API_KEY"], SERVER_KEY)

    def test_concurrent_requests_use_only_their_own_credentials(self):
        with TestClient(app) as client, ThreadPoolExecutor(max_workers=2) as pool:
            futures = [
                pool.submit(self.post, client, headers={"Authorization": f"Bearer {key}"})
                for key in (USER_A, USER_B)
            ]
            for future in futures:
                self.assertEqual(future.result()["classification_status"], "provider_failure")
        self.assertCountEqual(
            [call.kwargs["headers"]["Authorization"] for call in self.provider.call_args_list],
            [f"Bearer {USER_A}", f"Bearer {USER_B}"],
        )
        self.assertEqual(os.environ["GROQ_API_KEY"], SERVER_KEY)
