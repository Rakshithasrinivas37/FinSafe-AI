"""Offline tests; the encoder is intentionally mocked, not an accuracy test."""
import copy
import hashlib
import json
import tempfile
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch

from backend.app.services.retrieval.document_chunker import (
    build_chunk_registry,
    verify_processed_registry,
)
from backend.app.services.retrieval.document_loader import (
    RegistryValidationError,
    load_knowledge_registry,
    write_processed_registry,
)
from backend.app.services.retrieval.embedding_service import (
    DIMENSION,
    MAX_TOKENS,
    LocalEmbeddingEncoder,
    build_embedding_registry,
    main,
    validate_embedding,
    verify_chunk_manifest,
)
from backend.tests.test_document_loader import sample_registry


def valid_embedding() -> dict:
    return {"token_count": 12, "vector": [1.0] + [0.0] * (DIMENSION - 1)}


class FakeEncoder:
    def __init__(self):
        self.inputs = []

    def encode(self, texts):
        self.inputs.extend(texts)
        return [valid_embedding() for _ in texts]


class TestEmbeddingService(TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.raw = self.root / "raw.json"
        self.documents = self.root / "docs.json"
        self.chunks = self.root / "chunks.json"
        self.output = self.root / "vectors.json"
        self.raw.write_text(json.dumps(sample_registry()), encoding="utf-8")
        write_processed_registry(load_knowledge_registry(self.raw), self.documents)
        verified, digest = verify_processed_registry(self.documents, self.raw)
        self.manifest = build_chunk_registry(verified, digest)
        write_processed_registry(self.manifest, self.chunks)

    def test_manifest_lineage(self):
        manifest, digest = verify_chunk_manifest(self.chunks, self.documents, self.raw)
        self.assertEqual(manifest, self.manifest)
        self.assertEqual(digest, hashlib.sha256(self.chunks.read_bytes()).hexdigest())

    def test_tampered_manifest_rejected(self):
        self.manifest["chunks"][0]["text"] = "Unverified text."
        write_processed_registry(self.manifest, self.chunks)
        with self.assertRaises(RegistryValidationError):
            verify_chunk_manifest(self.chunks, self.documents, self.raw)

    def test_reference_never_embedded_and_ids_preserved(self):
        encoder = FakeEncoder()
        result = build_embedding_registry(self.manifest, "digest", encoder, {"model_id": "fake"})
        chunk = self.manifest["chunks"][0]
        self.assertEqual(encoder.inputs, [chunk["text"]])
        self.assertEqual(len(result["embeddings"]), 1)
        self.assertEqual(result["embeddings"][0]["chunk_id"], chunk["chunk_id"])
        self.assertEqual(result["embeddings"][0]["text_sha256"], chunk["text_sha256"])
        self.assertEqual(result["chunk_manifest_sha256"], "digest")
        self.assertFalse(result["deployment_approved"])

    def test_link_only_chunk_rejected_before_encoding(self):
        encoder = FakeEncoder()
        self.manifest["chunks"][0]["metadata"]["content_mode"] = "link_only"
        with self.assertRaises(RegistryValidationError):
            build_embedding_registry(self.manifest, "digest", encoder, {})
        self.assertEqual(encoder.inputs, [])

    def test_duplicate_chunk_id_rejected(self):
        self.manifest["chunks"].append(copy.deepcopy(self.manifest["chunks"][0]))
        with self.assertRaises(RegistryValidationError):
            build_embedding_registry(self.manifest, "digest", FakeEncoder(), {})

    def test_wrong_chunk_hash_rejected(self):
        self.manifest["chunks"][0]["text_sha256"] = "wrong"
        with self.assertRaises(RegistryValidationError):
            build_embedding_registry(self.manifest, "digest", FakeEncoder(), {})

    def test_valid_vector(self):
        validate_embedding(valid_embedding())

    def test_invalid_vector_length(self):
        result = valid_embedding()
        result["vector"].pop()
        with self.assertRaises(RegistryValidationError):
            validate_embedding(result)

    def test_nonfinite_vector(self):
        for value in (float("nan"), float("inf"), float("-inf"), True, "0"):
            result = valid_embedding()
            result["vector"][1] = value
            with (
                self.subTest(value=value),
                self.assertRaises(RegistryValidationError),
            ):
                validate_embedding(result)

    def test_nonunit_vector_rejected(self):
        for scale in (0.0, 2.0):
            result = valid_embedding()
            result["vector"][0] = scale
            with (
                self.subTest(scale=scale),
                self.assertRaises(RegistryValidationError),
            ):
                validate_embedding(result)

    def test_token_limits(self):
        for count in (0, MAX_TOKENS + 1, True, 12.5):
            result = valid_embedding()
            result["token_count"] = count
            with (
                self.subTest(count=count),
                self.assertRaises(RegistryValidationError),
            ):
                validate_embedding(result)

    def test_encoder_rejects_long_input_before_model_inference(self):
        encoder = LocalEmbeddingEncoder.__new__(LocalEmbeddingEncoder)
        encoder.tokenizer = Mock(return_value={"input_ids": [[0] * (MAX_TOKENS + 1)]})
        encoder.model = Mock()
        with self.assertRaises(RegistryValidationError):
            encoder.encode(["Synthetic test text."])
        self.assertIs(encoder.tokenizer.call_args.kwargs["truncation"], False)
        encoder.model.assert_not_called()

    def test_embedding_count_mismatch(self):
        encoder = FakeEncoder()
        with (
            patch.object(encoder, "encode", return_value=[]),
            self.assertRaises(RegistryValidationError),
        ):
            build_embedding_registry(self.manifest, "digest", encoder, {})

    def test_cli_no_overwrite(self):
        before = self.chunks.read_bytes()
        arguments = [
            "embed", "--registry", str(self.raw), "--documents", str(self.documents),
            "--chunks", str(self.chunks), "--output", str(self.chunks),
        ]
        with (
            patch("sys.argv", arguments),
            patch("backend.app.services.retrieval.embedding_service.resolve_model") as resolve,
            self.assertRaises(SystemExit) as error,
        ):
            main()
        self.assertEqual(error.exception.code, 1)
        resolve.assert_not_called()
        self.assertEqual(self.chunks.read_bytes(), before)

    def test_download_does_not_read_knowledge_files(self):
        with (
            patch("sys.argv", ["embed", "--download-model"]),
            patch("backend.app.services.retrieval.embedding_service.verify_chunk_manifest") as verify,
            patch(
                "backend.app.services.retrieval.embedding_service.resolve_model",
                return_value=(Path("fake_snapshot"), {"model_id": "fake"}),
            ) as resolve,
            patch("builtins.print"),
        ):
            main()
        resolve.assert_called_once_with(download=True)
        verify.assert_not_called()
