"""Validate vector indexing and exercise real Qdrant when installed."""
import copy
import hashlib
import json
import tempfile
from importlib.util import find_spec
from pathlib import Path
from unittest import TestCase, skipUnless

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
    MODEL_FILES,
    MODEL_ID,
    MODEL_REVISION,
    WEIGHTS_SHA256,
    build_embedding_registry,
)
from backend.app.services.retrieval.vector_store import (
    build_collection,
    join_embeddings,
    load_index_inputs,
    verify_collection,
)
from backend.tests.test_document_loader import sample_registry
from backend.tests.test_embedding_service import FakeEncoder

HAS_QDRANT = find_spec("qdrant_client") is not None


class TestVectorStore(TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.raw = self.root / "raw.json"
        self.documents = self.root / "documents.json"
        self.chunks = self.root / "chunks.json"
        self.embedding_path = self.root / "embeddings.json"

        source = sample_registry()
        third = copy.deepcopy(source["sources"][0])
        third.update(
            source_id="SG-003", url="https://www.scamshield.gov.sg/demo-third/",
            summary="A second, distinct synthetic guidance document.",
        )
        source["sources"].append(third)
        self.raw.write_text(json.dumps(source), encoding="utf-8")
        write_processed_registry(load_knowledge_registry(self.raw), self.documents)
        data, digest = verify_processed_registry(self.documents, self.raw)
        self.manifest = build_chunk_registry(data, digest)
        write_processed_registry(self.manifest, self.chunks)
        self.chunk_hash = hashlib.sha256(self.chunks.read_bytes()).hexdigest()

        # Synthetic fixture only. No real model inference is performed here.
        hashes = dict.fromkeys(MODEL_FILES, "0" * 64)
        hashes["model.safetensors"] = WEIGHTS_SHA256
        self.embeddings = build_embedding_registry(
            self.manifest, self.chunk_hash, FakeEncoder(), {
                "model_id": MODEL_ID,
                "revision": MODEL_REVISION,
                "dimension": DIMENSION,
                "max_tokens": MAX_TOKENS,
                "pooling": "attention_mask_mean",
                "normalization": "l2",
                "device": "cpu",
                "file_sha256": hashes,
            },
        )

    def join(self):
        return join_embeddings(self.manifest, self.chunk_hash, self.embeddings, "test-digest")

    def load(self):
        write_processed_registry(self.embeddings, self.embedding_path)
        return load_index_inputs(self.embedding_path, self.chunks, self.documents, self.raw)

    def test_joins_by_id_not_position(self):
        expected = self.join()
        self.embeddings["embeddings"].reverse()
        self.assertEqual(self.join(), expected)

    def test_payload_and_reference_separation(self):
        points = self.join()
        self.assertEqual(len(points), 2)
        self.assertEqual(len(self.manifest["references"]), 1)
        for point, chunk in zip(points, self.manifest["chunks"], strict=True):
            self.assertEqual(point["payload"]["chunk_id"], chunk["chunk_id"])
            self.assertEqual(point["payload"]["text"], chunk["text"])
            self.assertEqual(point["payload"]["url"], chunk["metadata"]["url"])
            self.assertEqual(point["payload"]["content_mode"], "summary")

    def test_duplicate_id_rejected(self):
        self.embeddings["embeddings"][1] = copy.deepcopy(self.embeddings["embeddings"][0])
        with self.assertRaises(RegistryValidationError):
            self.join()

    def test_unknown_id_rejected(self):
        self.embeddings["embeddings"][0]["chunk_id"] = "unknown"
        with self.assertRaises(RegistryValidationError):
            self.join()

    def test_missing_embedding_rejected(self):
        self.embeddings["embeddings"].pop()
        with self.assertRaises(RegistryValidationError):
            self.join()

    def test_wrong_document_id_rejected(self):
        self.embeddings["embeddings"][0]["document_id"] = "unknown"
        with self.assertRaises(RegistryValidationError):
            self.join()

    def test_wrong_text_hash_rejected(self):
        self.embeddings["embeddings"][0]["text_sha256"] = "bad"
        with self.assertRaises(RegistryValidationError):
            self.join()

    def test_wrong_manifest_hash_rejected(self):
        self.embeddings["chunk_manifest_sha256"] = "bad"
        with self.assertRaises(RegistryValidationError):
            self.join()

    def test_wrong_model_revision_rejected(self):
        self.embeddings["model"]["revision"] = "bad"
        with self.assertRaises(RegistryValidationError):
            self.join()

    def test_wrong_model_weights_rejected(self):
        self.embeddings["model"]["file_sha256"]["model.safetensors"] = "0" * 64
        with self.assertRaises(RegistryValidationError):
            self.join()

    def test_invalid_vector_rejected(self):
        self.embeddings["embeddings"][0]["vector"] = [0.0] * DIMENSION
        with self.assertRaises(RegistryValidationError):
            self.join()

    def test_versioned_index_is_deterministic(self):
        index, points = self.load()
        second, second_points = self.load()
        self.assertEqual(index, second)
        self.assertEqual(points, second_points)
        self.assertEqual(index["point_count"], 2)
        self.assertEqual(index["link_only_references"], 1)
        self.assertFalse(index["deployment_approved"])
        self.embeddings["embeddings"].reverse()
        changed, _ = self.load()
        self.assertNotEqual(changed["collection_name"], index["collection_name"])

    def test_changed_chunk_manifest_rejected(self):
        self.manifest["chunks"][0]["text"] = "Tampered text."
        write_processed_registry(self.manifest, self.chunks)
        with self.assertRaises(RegistryValidationError):
            self.load()

    @skipUnless(HAS_QDRANT, "Qdrant client is not installed.")
    def test_persistent_qdrant_round_trip_and_repeat(self):
        from qdrant_client import QdrantClient

        index, points = self.load()
        collection = index["collection_name"]
        path = self.root / "qdrant"
        client = QdrantClient(path=str(path))
        try:
            self.assertEqual(build_collection(client, collection, points), "created")
            self.assertEqual(build_collection(client, collection, points), "reused_verified")
        finally:
            client.close()

        reopened = QdrantClient(path=str(path))
        try:
            verify_collection(reopened, collection, points)
            self.assertEqual(reopened.count(collection_name=collection, exact=True).count, 2)
        finally:
            reopened.close()

    @skipUnless(HAS_QDRANT, "Qdrant client is not installed.")
    def test_existing_mismatched_collection_not_overwritten(self):
        from qdrant_client import QdrantClient
        from qdrant_client.models import Distance, VectorParams

        index, points = self.load()
        collection = index["collection_name"]
        client = QdrantClient(":memory:")
        try:
            client.create_collection(
                collection_name=collection,
                vectors_config=VectorParams(size=2, distance=Distance.DOT),
            )
            with self.assertRaises(RegistryValidationError):
                build_collection(client, collection, points)
            self.assertEqual(client.get_collection(collection).config.params.vectors.size, 2)
        finally:
            client.close()
