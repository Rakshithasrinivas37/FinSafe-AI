"""Regression tests for offline document chunking and provenance."""
import copy
import hashlib
import json
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from backend.app.services.retrieval.document_chunker import (
    build_chunk_registry,
    main,
    split_text,
    verify_processed_registry,
)
from backend.app.services.retrieval.document_loader import (
    RegistryValidationError,
    load_knowledge_registry,
    write_processed_registry,
)
from backend.tests.test_document_loader import sample_registry


class TestDocumentChunker(TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.raw = self.root / "raw.json"
        self.processed = self.root / "processed.json"
        self.output = self.root / "chunks.json"
        self.raw.write_text(json.dumps(sample_registry()), encoding="utf-8")
        self.registry = load_knowledge_registry(self.raw)
        write_processed_registry(self.registry, self.processed)

    def test_short_document_kept_whole(self):
        text = "Verify unfamiliar requests independently."
        result = split_text(text)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["text"], text)
        self.assertEqual(result[0]["start_char"], 0)
        self.assertEqual(result[0]["end_char"], len(text))

    def test_long_document_overlap(self):
        chunks = split_text("a b c d e f g h", max_words=4, overlap_words=2)
        self.assertEqual(
            [chunk["text"] for chunk in chunks],
            ["a b c d", "c d e f", "e f g h"],
        )

    def test_zero_overlap(self):
        chunks = split_text("a b c d e", max_words=2, overlap_words=0)
        self.assertEqual([chunk["text"] for chunk in chunks], ["a b", "c d", "e"])

    def test_maximum_equals_document_length(self):
        self.assertEqual(len(split_text("a b c", 3, 2)), 1)

    def test_exact_offsets_unicode_and_whitespace(self):
        text = "Café  ☕\nSingapore — verify."
        for chunk in split_text(text, max_words=3, overlap_words=1):
            self.assertEqual(
                text[chunk["start_char"]:chunk["end_char"]],
                chunk["text"],
            )
            self.assertLessEqual(chunk["word_count"], 3)

    def test_every_word_covered(self):
        words = [f"word{i}" for i in range(23)]
        chunks = split_text(" ".join(words), max_words=7, overlap_words=3)
        recovered = {word for chunk in chunks for word in chunk["text"].split()}
        self.assertEqual(recovered, set(words))
        self.assertEqual(chunks[-1]["text"].split()[-1], words[-1])

    def test_invalid_config(self):
        for max_words, overlap in ((0, 0), (5, 5), (5, -1), (5, 9), (True, 0)):
            with (
                self.subTest(max_words=max_words, overlap=overlap),
                self.assertRaises(RegistryValidationError),
            ):
                split_text("sample text", max_words, overlap)

    def test_empty_text_rejected(self):
        with self.assertRaises(RegistryValidationError):
            split_text(" \n ")

    def test_manifest_metadata_and_reference_separation(self):
        result = build_chunk_registry(self.registry, "test-hash")
        self.assertEqual(len(result["chunks"]), 1)
        self.assertEqual(len(result["references"]), 1)
        chunk = result["chunks"][0]
        self.assertEqual(chunk["metadata"], self.registry["documents"][0]["metadata"])
        self.assertEqual(chunk["document_id"], "SG-001")
        self.assertEqual(result["references"], self.registry["references"])
        self.assertEqual(result["source_sha256"], self.registry["source_sha256"])
        self.assertFalse(result["deployment_approved"])

    def test_chunk_id_and_digest_are_deterministic(self):
        first = build_chunk_registry(self.registry, "test-hash")
        second = build_chunk_registry(self.registry, "test-hash")
        self.assertEqual(first, second)
        chunk = first["chunks"][0]
        digest = hashlib.sha256(chunk["text"].encode("utf-8")).hexdigest()
        self.assertTrue(chunk["chunk_id"].endswith(digest[:12]))
        self.assertEqual(chunk["text_sha256"], digest)

    def test_no_cross_document_chunks(self):
        registry = copy.deepcopy(self.registry)
        duplicate = copy.deepcopy(registry["documents"][0])
        duplicate.update(document_id="SG-003", text="Separate second document.")
        duplicate["metadata"]["source_id"] = "SG-003"
        registry["documents"].append(duplicate)
        result = build_chunk_registry(registry, "test-hash")
        self.assertEqual(
            [chunk["document_id"] for chunk in result["chunks"]],
            ["SG-001", "SG-003"],
        )
        self.assertEqual(result["chunks"][1]["text"], "Separate second document.")

    def test_link_only_document_rejected(self):
        self.registry["documents"][0]["metadata"]["content_mode"] = "link_only"
        with self.assertRaises(RegistryValidationError):
            build_chunk_registry(self.registry, "test-hash")

    def test_verifies_processed_artifact(self):
        verified, digest = verify_processed_registry(self.processed, self.raw)
        self.assertEqual(verified, self.registry)
        self.assertEqual(digest, hashlib.sha256(self.processed.read_bytes()).hexdigest())

    def test_tampered_processed_artifact_rejected(self):
        self.registry["documents"][0]["text"] = "Modified guidance."
        write_processed_registry(self.registry, self.processed)
        with self.assertRaises(RegistryValidationError):
            verify_processed_registry(self.processed, self.raw)

    def test_changed_raw_registry_rejected(self):
        source = sample_registry()
        source["sources"][0]["summary"] = "New guidance."
        self.raw.write_text(json.dumps(source), encoding="utf-8")
        with self.assertRaises(RegistryValidationError):
            verify_processed_registry(self.processed, self.raw)

    def test_cli_writes_manifest_without_changing_inputs(self):
        raw_before = self.raw.read_bytes()
        processed_before = self.processed.read_bytes()
        arguments = [
            "chunker", "--input", str(self.processed), "--registry", str(self.raw),
            "--output", str(self.output),
        ]
        with patch("sys.argv", arguments), patch("builtins.print"):
            main()
        result = json.loads(self.output.read_text())
        self.assertEqual(len(result["chunks"]), 1)
        self.assertEqual(self.raw.read_bytes(), raw_before)
        self.assertEqual(self.processed.read_bytes(), processed_before)

    def test_cli_rejects_input_overwrite(self):
        for path in (self.raw, self.processed):
            before = path.read_bytes()
            arguments = [
                "chunker", "--input", str(self.processed), "--registry", str(self.raw),
                "--output", str(path),
            ]
            with (
                self.subTest(path=path),
                patch("sys.argv", arguments),
                self.assertRaises(SystemExit) as error,
            ):
                main()
            self.assertEqual(error.exception.code, 1)
            self.assertEqual(path.read_bytes(), before)
