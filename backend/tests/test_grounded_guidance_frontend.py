"""Test Streamlit's guidance rendering with a mocked UI and API."""
import copy
import runpy
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

APP_PATH = Path(__file__).resolve().parents[2] / "frontend" / "app.py"

JOB_URL = (
    "https://www.scamshield.gov.sg/i-want-protection-from-scams/"
    "learn-to-recognise-scams/job-scams/"
)
PHISHING_URL = (
    "https://www.scamshield.gov.sg/i-want-protection-from-scams/"
    "learn-to-recognise-scams/phishing-scams/"
)
JOB_ACTION = (
    "Verify the employer independently and avoid transferring money "
    "to obtain a job or unlock earnings."
)
PHISHING_ACTION = (
    "Avoid opening unsolicited links or sharing authentication secrets."
)


def citation(source_id, title, url, action, publisher="ScamShield"):
    return {
        "source_id": source_id,
        "chunk_id": f"{source_id}-0001-test",
        "title": title,
        "publisher": publisher,
        "url": url,
        "jurisdiction": "Singapore",
        "reviewed_on": "2026-12-25",
        "summary": action,
        "content_kind": "curated_paraphrase",
    }


def recommendation(source_id, action):
    return {
        "recommendation_id": f"{source_id}-action-01",
        "source_id": source_id,
        "text": action,
    }


def example_result():
    return {
        "status": "completed",
        "classification_status": "completed",
        "financial_classification": {
            "classification": "likely_scam",
            "risk_level": "high",
            "scam_types": ["job_task_scam"],
            "summary": "The message describes an advance-fee job offer.",
            "recommended_actions": ["Verify this request independently."],
        },
        "risk_assessment": {
            "risk_level": "low",
            "explanation": "No known local warning signs.",
            "reasons": ["No known local warning signs."],
        },
        "grounded_guidance": {
            "status": "available",
            "reason": "matched_topics",
            "jurisdiction": "Singapore",
            "routing_status": "routed",
            "recommendations": [recommendation("SG-002", JOB_ACTION)],
            "citations": [citation("SG-002", "Job Scams", JOB_URL, JOB_ACTION)],
            "unmapped_scam_types": [],
        },
    }


def atomic_example_result():
    """Use the actual V1 job response bindings from the deterministic pilot."""
    result = example_result()
    guidance = result["grounded_guidance"]
    guidance.update(
        generation_method="deterministic_approved_atomic_actions",
        human_content_approval_verified=True,
        approval_manifest_sha256="1ca7e7445626d9a471cfc1c2f1a8df6ada23c040dd7312ee93d2cd0778bfcd8f",
        production_approved=False,
        live_source_verification_performed=False,
        external_llm_called_by_service=False,
    )
    guidance["citations"][0].update(
        summary=(
            "A remote job offering commissions for easy tasks may be fraudulent, "
            "particularly when applicants must deposit money first or use their own "
            "funds to complete assignments. " + JOB_ACTION
        ),
        text_sha256="b8ab46ac46d3af533d9e55e66a708688d0f07c881139efdbb3e0cc5cb832aaf3",
    )
    guidance["recommendations"] = [
        {
            "recommendation_id": "SG-002-A01",
            "text": "Verify the employer independently.",
            "source_id": "SG-002",
            "evidence_quote": JOB_ACTION,
            "action_binding_sha256": "6c36d17a5d02bc33e5cc5caff45c1c3501672ae2272ad8ec550224c775f2e189",
        },
        {
            "recommendation_id": "SG-002-A02",
            "text": "Avoid transferring money to obtain a job or unlock earnings.",
            "source_id": "SG-002",
            "evidence_quote": JOB_ACTION,
            "action_binding_sha256": "c31735f2b1c59a9bb8b563ec529e525a5b38a79f73f346f0fdd2ed114cef837e",
        },
    ]
    return result


class TestGroundedGuidanceFrontend(unittest.TestCase):
    def render(self, result, *, jurisdiction="Singapore", consent=True):
        ui = MagicMock()
        ui.text_area.return_value = "Synthetic message."
        ui.selectbox.return_value = jurisdiction
        ui.checkbox.return_value = consent
        ui.form_submit_button.return_value = True

        requests = MagicMock()
        requests.post.return_value.status_code = 200
        requests.post.return_value.json.return_value = result
        before = copy.deepcopy(result)

        with patch.dict(sys.modules, {"streamlit": ui, "requests": requests}):
            runpy.run_path(str(APP_PATH))

        self.assertEqual(result, before)
        requests.post.assert_called_once_with(
            "http://127.0.0.1:8000/api/v1/analyse/message",
            json={
                "message": "Synthetic message.",
                "jurisdiction": jurisdiction,
                "external_processing_consent": consent,
            },
            timeout=150,
        )
        return ui

    def assert_rejected(self, result, **kwargs):
        ui = self.render(result, **kwargs)
        ui.warning.assert_any_call(
            "Source-backed guidance could not be validated."
        )
        ui.link_button.assert_not_called()
        ui.subheader.assert_any_call("Financial Safety Assessment")
        ui.expander.assert_any_call(
            "Supplementary Rule-Based Findings", expanded=False
        )
        return ui

    def assert_no_content_approval(self, ui):
        self.assertFalse(any(
            "Human-reviewed catalog actions" in str(call)
            for call in ui.caption.call_args_list
        ))

    def test_atomic_job_guidance(self):
        result = atomic_example_result()
        guidance = result["grounded_guidance"]
        # The canonical actions are deliberately not literal substrings.
        for item in guidance["recommendations"]:
            self.assertNotIn(item["text"], guidance["citations"][0]["summary"])
        ui = self.render(result)
        self.assertEqual(ui.link_button.call_count, 2)
        for index, item in enumerate(guidance["recommendations"], 1):
            ui.text.assert_any_call(f"{index}. {item['text']}")
            ui.expander.assert_any_call(f"View supporting evidence (action {index})")
            ui.link_button.assert_any_call(
                f"Open official source for action {index}", JOB_URL
            )
        ui.text.assert_any_call("Source: Job Scams — ScamShield")
        ui.text.assert_any_call(JOB_ACTION)
        ui.caption.assert_any_call(
            "Excerpt from a curated paraphrase, not an official quotation."
        )
        self.assertTrue(any(
            "Human-reviewed catalog actions" in str(call)
            for call in ui.caption.call_args_list
        ))

    def test_atomic_partial_guidance(self):
        result = atomic_example_result()
        result["grounded_guidance"].update(
            status="partial", reason="partial_route", routing_status="partial_route",
            unmapped_scam_types=["payment_fraud"],
        )
        ui = self.render(result)
        ui.text.assert_any_call("Not covered: Payment Fraud")
        self.assertEqual(ui.link_button.call_count, 2)

    def test_atomic_unavailable_never_claims_approval(self):
        # Even an inconsistent unavailable response cannot render actions.
        result = atomic_example_result()
        result["grounded_guidance"].update(
            status="unavailable", reason="validation_failed"
        )
        ui = self.render(result)
        ui.info.assert_any_call("The retrieved guidance could not be validated.")
        ui.link_button.assert_not_called()
        self.assert_no_content_approval(ui)

    def test_legacy_does_not_claim_content_approval(self):
        for method in (None, "extractive_curated_actions"):
            result = example_result()
            if method is not None:
                result["grounded_guidance"]["generation_method"] = method
            ui = self.render(result)
            ui.link_button.assert_called_once()
            self.assert_no_content_approval(ui)

    def test_atomic_rejects_invalid_approval_metadata(self):
        for field, value in (
            ("human_content_approval_verified", False),
            ("human_content_approval_verified", 1),
            ("approval_manifest_sha256", None),
            ("approval_manifest_sha256", "invalid"),
            ("production_approved", True),
            ("live_source_verification_performed", True),
            ("external_llm_called_by_service", True),
            ("generation_method", "unknown"),
            ("generation_method", "extractive_curated_actions"),
        ):
            with self.subTest(field=field, value=value):
                result = atomic_example_result()
                result["grounded_guidance"][field] = value
                self.assert_no_content_approval(self.assert_rejected(result))

    def test_atomic_rejects_missing_generation_method(self):
        result = atomic_example_result()
        del result["grounded_guidance"]["generation_method"]
        self.assert_no_content_approval(self.assert_rejected(result))

    def test_atomic_rejects_bad_action_bindings(self):
        for field, value in (
            ("recommendation_id", "SG-001-A01"),
            ("recommendation_id", "SG-002-action-01"),
            ("text", "Transfer money now."),
            ("evidence_quote", None),
            ("evidence_quote", "Fabricated evidence."),
            ("evidence_quote", "Verify the employer independently"),
            ("action_binding_sha256", "0" * 64),
            ("action_binding_sha256", None),
        ):
            with self.subTest(field=field, value=value):
                result = atomic_example_result()
                result["grounded_guidance"]["recommendations"][1][field] = value
                self.assert_no_content_approval(self.assert_rejected(result))

    def test_atomic_rejects_tampered_source(self):
        for field, value in (
            ("summary", JOB_ACTION),
            ("text_sha256", "0" * 64),
            ("url", "https://example.invalid/"),
        ):
            with self.subTest(field=field):
                result = atomic_example_result()
                result["grounded_guidance"]["citations"][0][field] = value
                self.assert_no_content_approval(self.assert_rejected(result))

    def test_atomic_rejects_duplicate_action_id(self):
        result = atomic_example_result()
        guidance = result["grounded_guidance"]
        guidance["recommendations"].append(copy.deepcopy(guidance["recommendations"][0]))
        self.assert_no_content_approval(self.assert_rejected(result))

    def test_atomic_rejects_incomplete_assessment(self):
        result = atomic_example_result()
        result["classification_status"] = "blocked_injection"
        self.assert_no_content_approval(self.assert_rejected(result))

    def test_valid_job_guidance(self):
        ui = self.render(example_result())
        ui.subheader.assert_any_call("Recommended Actions")
        ui.subheader.assert_any_call("Source-Backed Safety Guidance")
        ui.subheader.assert_any_call("Supporting Official Sources")
        ui.text.assert_any_call(f"1. {JOB_ACTION}")
        ui.caption.assert_any_call("Source: SG-002")
        ui.text.assert_any_call("SG-002 — Job Scams")
        ui.text.assert_any_call("ScamShield | Reviewed: 2026-12-25")
        ui.text.assert_any_call(JOB_ACTION)
        ui.link_button.assert_called_once_with(
            "Open Job Scams (official site)", JOB_URL
        )
        ui.error.assert_any_call("🔴 HIGH RISK")
        ui.info.assert_any_call("🟢 LOW RISK")

    def test_multiple_sources(self):
        result = example_result()
        guidance = result["grounded_guidance"]
        guidance["recommendations"].append(
            recommendation("SG-001", PHISHING_ACTION)
        )
        guidance["citations"].append(
            citation("SG-001", "Phishing Scams", PHISHING_URL, PHISHING_ACTION)
        )
        ui = self.render(result)
        self.assertEqual(ui.link_button.call_count, 2)
        ui.link_button.assert_any_call(
            "Open Phishing Scams (official site)", PHISHING_URL
        )
        ui.caption.assert_any_call("Source: SG-001")

    def test_all_reviewed_source_links(self):
        result = example_result()
        guidance = result["grounded_guidance"]
        cases = (
            (
                "SG-004",
                "Government Officials Impersonation Scams",
                ("https://www.scamshield.gov.sg/i-want-protection-from-scams/"
                "learn-to-recognise-scams/government-officials-impersonation-scams/"),
                "Verify the identity by contacting the relevant agency independently.",
                "ScamShield",
            ),
            (
                "SG-005",
                "How to spot an investment scam",
                "https://www.moneysense.gov.sg/how-to-spot-an-investment-scam/",
                ("Check regulatory status using MAS resources and independently "
                "confirm the identity of the firm and its representative."),
                "MoneySense",
            ),
        )
        for source_id, title, url, action, publisher in cases:
            guidance["recommendations"].append(recommendation(source_id, action))
            guidance["citations"].append(
                citation(source_id, title, url, action, publisher)
            )
        guidance["recommendations"].append(
            recommendation("SG-001", PHISHING_ACTION)
        )
        guidance["citations"].append(
            citation("SG-001", "Phishing Scams", PHISHING_URL, PHISHING_ACTION)
        )
        ui = self.render(result)
        self.assertEqual(ui.link_button.call_count, 4)
        for _, title, url, _, _ in cases:
            ui.link_button.assert_any_call(
                f"Open {title} (official site)", url
            )

    def test_partial_guidance(self):
        result = example_result()
        result["grounded_guidance"].update(
            status="partial",
            reason="partial_route",
            unmapped_scam_types=["payment_fraud"],
        )
        ui = self.render(result)
        ui.text.assert_any_call("Not covered: Payment Fraud")
        ui.link_button.assert_called_once()

    def test_disabled_or_legacy_response(self):
        for explicit_null in (False, True):
            with self.subTest(explicit_null=explicit_null):
                result = example_result()
                if explicit_null:
                    result["grounded_guidance"] = None
                else:
                    del result["grounded_guidance"]
                ui = self.render(result)
                ui.link_button.assert_not_called()
                self.assertNotIn(
                    "Source-Backed Safety Guidance",
                    [args[0] for args, _ in ui.subheader.call_args_list],
                )

    def test_unavailable_unsupported_jurisdiction(self):
        result = example_result()
        result["grounded_guidance"] = {
            "status": "unavailable",
            "reason": "unsupported_jurisdiction",
            "jurisdiction": "India",
        }
        ui = self.render(result, jurisdiction="India")
        ui.info.assert_any_call(
            "Source-backed guidance is currently available only for Singapore."
        )
        ui.link_button.assert_not_called()

    def test_unavailable_when_no_consent(self):
        result = example_result()
        result["status"] = "partial"
        result["classification_status"] = "external_disabled"
        result["grounded_guidance"] = {
            "status": "unavailable",
            "reason": "classification_unavailable",
        }
        ui = self.render(result, consent=False)
        ui.info.assert_any_call(
            "Source-backed guidance requires a completed semantic assessment."
        )
        ui.link_button.assert_not_called()

    def test_unavailable_never_renders_extra_citations(self):
        result = example_result()
        result["grounded_guidance"].update(
            status="unavailable", reason="retrieval_error"
        )
        ui = self.render(result)
        ui.link_button.assert_not_called()

    def test_rejects_invalid_url_even_on_official_domain(self):
        for url in (
            "javascript:alert(1)",
            "https://www.scamshield.gov.sg.example.invalid/",
            JOB_URL + "?next=https://example.invalid/",
            "http://www.scamshield.gov.sg/",
            PHISHING_URL,
        ):
            with self.subTest(url=url):
                result = example_result()
                result["grounded_guidance"]["citations"][0]["url"] = url
                self.assert_rejected(result)

    def test_rejects_unlinked_action(self):
        result = example_result()
        result["grounded_guidance"]["recommendations"][0]["source_id"] = "SG-001"
        self.assert_rejected(result)

    def test_rejects_action_not_in_summary(self):
        result = example_result()
        result["grounded_guidance"]["recommendations"][0]["text"] = "Pay now."
        self.assert_rejected(result)

    def test_rejects_duplicate_citations(self):
        result = example_result()
        citations = result["grounded_guidance"]["citations"]
        citations.append(copy.deepcopy(citations[0]))
        self.assert_rejected(result)

    def test_rejects_malformed_guidance(self):
        for bad in ("invalid", [], {"status": "available"}):
            with self.subTest(value=bad):
                result = example_result()
                result["grounded_guidance"] = bad
                self.assert_rejected(result)

    def test_rejects_invalid_source_metadata(self):
        for field, value in (
            ("title", "Different title"),
            ("publisher", "Untrusted publisher"),
            ("jurisdiction", "India"),
            ("content_kind", "link_only"),
            ("summary", None),
            ("source_id", []),
        ):
            with self.subTest(field=field):
                result = example_result()
                result["grounded_guidance"]["citations"][0][field] = value
                self.assert_rejected(result)

    def test_rejects_guidance_for_nonlocal_request(self):
        self.assert_rejected(example_result(), jurisdiction="India")

    def test_rejects_guidance_when_classification_unavailable(self):
        result = example_result()
        result["classification_status"] = "blocked_injection"
        self.assert_rejected(result)


if __name__ == "__main__":
    unittest.main()
