"""Local regression tests for the Singapore document-ingestion boundary."""
import copy
import hashlib
import json
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from backend.app.services.retrieval.document_loader import (
    RegistryValidationError,
    load_knowledge_registry,
    main,
)


def sample_registry() -> dict:
    seed = {
        "source_id": "SG-001",
        "jurisdiction": "Singapore",
        "language": "en",
        "publisher": "ScamShield",
        "title": "Phishing",
        "url": "https://www.scamshield.gov.sg/sample-phishing/",
        "topics": ["phishing", "credential_request"],
        "reviewed_on": "2026-12-25",
        "content_mode": "summary",
        "summary": "Verify unfamiliar requests independently.\n Never share secrets.",
    }
    reference = {
        **seed,
        "source_id": "SG-002",
        "title": "Bank contacts",
        "url": "https://www.scamshield.gov.sg/bank-s-anti-scam-hotline/",
        "topics": ["bank_contacts"],
        "content_mode": "link_only",
        "summary": "Consult the live contact directory.",
    }
    return {
        "schema_version": "1.0",
        "registry_id": "test_sg_registry",
        "jurisdiction": "Singapore",
        "reviewed_on": "2026-12-25",
        "review_method": "Synthetic test fixture.",
        "content_policy": {
            "summary": "Pilot summaries.",
            "link_only": "Navigation only.",
            "refresh_policy": "Recheck before deployment.",
            "usage_limit": "No website copying.",
        },
        "sources": [seed, reference],
    }


class TestDocumentLoader(TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "sources.json"
        self.registry = sample_registry()

    def write_registry(self):
        self.path.write_text(json.dumps(self.registry), encoding="utf-8")

    def load(self):
        self.write_registry()
        return load_knowledge_registry(self.path)

    def reject(self):
        with self.assertRaises(RegistryValidationError):
            self.load()

    def test_separates_guidance_and_references(self):
        result = self.load()
        self.assertEqual(len(result["documents"]), 1)
        self.assertEqual(len(result["references"]), 1)
        self.assertEqual(result["documents"][0]["document_id"], "SG-001")
        self.assertNotIn("text", result["references"][0])
        self.assertFalse(result["deployment_approved"])

    def test_preserves_metadata_and_policy(self):
        result = self.load()
        expected = dict(self.registry["sources"][0])
        expected.pop("summary")
        self.assertEqual(result["documents"][0]["metadata"], expected)
        self.assertEqual(result["content_policy"], self.registry["content_policy"])
        self.assertEqual(result["review_method"], self.registry["review_method"])

    def test_normalizes_whitespace_and_preserves_source(self):
        self.write_registry()
        before = self.path.read_bytes()
        result = load_knowledge_registry(self.path)
        self.assertEqual(
            result["documents"][0]["text"],
            "Verify unfamiliar requests independently. Never share secrets.",
        )
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(result["source_sha256"], hashlib.sha256(before).hexdigest())

    def test_duplicate_id_rejected(self):
        self.registry["sources"][1]["source_id"] = "SG-001"
        self.reject()

    def test_duplicate_url_rejected(self):
        self.registry["sources"][1]["url"] = self.registry["sources"][0]["url"].rstrip("/")
        self.reject()

    def test_duplicate_guidance_rejected(self):
        other = copy.deepcopy(self.registry["sources"][0])
        other.update(source_id="SG-003", url="https://www.scamshield.gov.sg/demo/")
        other["summary"] = "verify unfamiliar requests independently. Never share secrets."
        self.registry["sources"].append(other)
        self.reject()

    def test_untrusted_urls_rejected(self):
        for url in (
            "http://www.scamshield.gov.sg/example/",
            "https://www.scamshield.gov.sg.evil.invalid/example/",
            "https://www.scamshield.gov.sg@evil.invalid/example/",
            "https://www.scamshield.gov.sg:443/example/",
            "https://www.scamshield.gov.sg/example/?redirect=evil",
            "https://www.scamshield.gov.sg/../example/",
            "https://www.scamshield.gov.sg/%2e%2e/example/",
            "https://www.scamshield.gov.sg/example/#anchor",
            "https://www.moneysense.gov.sg/example/",
        ):
            with self.subTest(url=url):
                self.registry["sources"][0]["url"] = url
                self.reject()

    def test_live_reference_promotion_rejected(self):
        self.registry["sources"][1]["content_mode"] = "summary"
        self.reject()

    def test_invalid_mode_rejected(self):
        self.registry["sources"][0]["content_mode"] = "full_page"
        self.reject()

    def test_unsupported_jurisdiction_rejected(self):
        self.registry["sources"][0]["jurisdiction"] = "India"
        self.reject()

    def test_missing_field_rejected(self):
        del self.registry["sources"][0]["title"]
        self.reject()

    def test_unknown_field_rejected(self):
        self.registry["sources"][0]["raw_html"] = "Unreviewed content"
        self.reject()

    def test_blank_summary_rejected(self):
        self.registry["sources"][0]["summary"] = " \n "
        self.reject()

    def test_invalid_topics_rejected(self):
        for topics in ([], "phishing", ["Phishing"], ["phishing", "phishing"], [1]):
            with self.subTest(topics=topics):
                self.registry["sources"][0]["topics"] = topics
                self.reject()

    def test_invalid_date_rejected(self):
        self.registry["sources"][0]["reviewed_on"] = "2026-02-30"
        self.reject()

    def test_unsupported_schema_rejected(self):
        self.registry["schema_version"] = "2.0"
        self.reject()

    def test_duplicate_json_key_rejected(self):
        self.path.write_text('{"schema_version":"1.0","schema_version":"2.0"}')
        with self.assertRaises(RegistryValidationError):
            load_knowledge_registry(self.path)

    def test_invalid_json_rejected(self):
        self.path.write_text("{")
        with self.assertRaises(RegistryValidationError):
            load_knowledge_registry(self.path)

    def test_cli_writes_only_valid_output(self):
        self.write_registry()
        output = self.path.parent / "processed.json"
        with (
            patch("sys.argv", ["loader", "--input", str(self.path), "--output", str(output)]),
            patch("builtins.print"),
        ):
            main()
        result = json.loads(output.read_text())
        self.assertEqual(len(result["documents"]), 1)

        before = output.read_bytes()
        self.registry["sources"][0]["summary"] = ""
        self.write_registry()
        with (
            patch("sys.argv", ["loader", "--input", str(self.path), "--output", str(output)]),
            self.assertRaises(SystemExit) as error,
        ):
            main()
        self.assertEqual(error.exception.code, 1)
        self.assertEqual(output.read_bytes(), before)

    def test_cli_cannot_overwrite_input(self):
        self.write_registry()
        before = self.path.read_bytes()
        with (
            patch("sys.argv", ["loader", "--input", str(self.path), "--output", str(self.path)]),
            self.assertRaises(SystemExit) as error,
        ):
            main()
        self.assertEqual(error.exception.code, 1)
        self.assertEqual(self.path.read_bytes(), before)
