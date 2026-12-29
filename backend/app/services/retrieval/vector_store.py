"""Build and verify a persistent local Qdrant index for FinSafe AI's pilot.

Only previously verified guidance chunks are indexed. This command does not
load the embedding model, download data, or analyze user messages.
"""
import argparse
import hashlib
import json
import math
import re
import uuid
from importlib.metadata import version
from pathlib import Path

from backend.app.services.retrieval.document_loader import (
    DEFAULT_ROOT,
    RegistryValidationError,
    require,
    unique_object,
    write_processed_registry,
)
from backend.app.services.retrieval.embedding_service import (
    DIMENSION,
    MAX_TOKENS,
    MODEL_FILES,
    MODEL_ID,
    MODEL_REVISION,
    WEIGHTS_SHA256,
    validate_embedding,
    verify_chunk_manifest,
)

EMBEDDING_FIELDS = {
    "schema_version", "registry_id", "jurisdiction", "source_sha256",
    "chunk_manifest_sha256", "model", "embeddings", "deployment_approved",
}
ROW_FIELDS = {"chunk_id", "document_id", "text_sha256", "token_count", "vector"}


def validate_model_metadata(model: dict) -> None:
    require(isinstance(model, dict), "Missing embedding model metadata.")
    expected = {
        "model_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "dimension": DIMENSION,
        "max_tokens": MAX_TOKENS,
        "pooling": "attention_mask_mean",
        "normalization": "l2",
        "device": "cpu",
    }
    require(
        all(model.get(key) == value for key, value in expected.items()),
        "Embedding model configuration mismatch.",
    )
    hashes = model.get("file_sha256")
    require(isinstance(hashes, dict), "Missing model file hashes.")
    require(set(hashes) == set(MODEL_FILES), "Model file hash coverage mismatch.")
    require(
        all(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) for value in hashes.values()),
        "Invalid model file digest.",
    )
    require(hashes["model.safetensors"] == WEIGHTS_SHA256, "Unexpected model weight digest.")


def join_embeddings(
    manifest: dict, manifest_hash: str, embeddings: dict, embedding_hash: str,
) -> list[dict]:
    """Join vectors with their verified source chunks without using row order."""
    require(isinstance(embeddings, dict), "Invalid embedding artifact.")
    require(set(embeddings) == EMBEDDING_FIELDS, "Embedding artifact fields mismatch.")
    require(embeddings["schema_version"] == "1.0", "Unsupported embedding schema.")
    require(embeddings["deployment_approved"] is False, "Unexpected deployment status.")
    require(embeddings["registry_id"] == manifest["registry_id"], "Registry mismatch.")
    require(embeddings["jurisdiction"] == manifest["jurisdiction"], "Jurisdiction mismatch.")
    require(embeddings["source_sha256"] == manifest["source_sha256"], "Source hash mismatch.")
    require(embeddings["chunk_manifest_sha256"] == manifest_hash, "Chunk manifest hash mismatch.")
    validate_model_metadata(embeddings["model"])

    chunks = manifest["chunks"]
    by_id = {chunk["chunk_id"]: chunk for chunk in chunks}
    require(bool(chunks) and len(by_id) == len(chunks), "Invalid or duplicate source chunks.")
    rows = embeddings["embeddings"]
    require(isinstance(rows, list) and len(rows) == len(chunks), "Embedding count mismatch.")

    points = []
    seen: set[str] = set()
    for row in rows:
        require(isinstance(row, dict) and set(row) == ROW_FIELDS, "Invalid embedding row fields.")
        chunk_id = row["chunk_id"]
        require(isinstance(chunk_id, str) and chunk_id in by_id, "Unknown chunk ID.")
        require(chunk_id not in seen, "Duplicate embedding chunk ID.")
        chunk = by_id[chunk_id]
        require(chunk["metadata"]["content_mode"] == "summary", "Only guidance may be indexed.")
        require(row["document_id"] == chunk["document_id"], "Document ID mismatch.")
        require(row["text_sha256"] == chunk["text_sha256"], "Chunk text hash mismatch.")
        validate_embedding(row)

        # Qdrant accepts UUID strings as point IDs.
        point_id = str(uuid.uuid5(
            uuid.NAMESPACE_URL, f"finsafe:{manifest['registry_id']}:{chunk_id}",
        ))
        points.append({
            "id": point_id,
            "vector": row["vector"],
            "payload": {
                **chunk["metadata"],
                "chunk_id": chunk_id,
                "document_id": chunk["document_id"],
                "text": chunk["text"],
                "text_sha256": chunk["text_sha256"],
                "start_char": chunk["start_char"],
                "end_char": chunk["end_char"],
                "token_count": row["token_count"],
                "embedding_manifest_sha256": embedding_hash,
                "model_revision": MODEL_REVISION,
            },
        })
        seen.add(chunk_id)

    require(seen == set(by_id), "Missing embeddings.")
    return sorted(points, key=lambda point: point["payload"]["chunk_id"])


def load_index_inputs(
    embedding_path: Path, chunk_path: Path, documents_path: Path, raw_path: Path,
) -> tuple[dict, list[dict]]:
    manifest, manifest_hash = verify_chunk_manifest(chunk_path, documents_path, raw_path)
    raw = embedding_path.read_bytes()
    try:
        embeddings = json.loads(raw, object_pairs_hook=unique_object)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise RegistryValidationError("Invalid embedding artifact JSON.") from exc
    digest = hashlib.sha256(raw).hexdigest()
    points = join_embeddings(manifest, manifest_hash, embeddings, digest)
    # Changing the input artifacts creates a new collection rather than deleting an old one.
    index = {
        "schema_version": "1.0",
        "registry_id": manifest["registry_id"],
        "jurisdiction": manifest["jurisdiction"],
        "source_sha256": manifest["source_sha256"],
        "chunk_manifest_sha256": manifest_hash,
        "embedding_manifest_sha256": digest,
        "collection_name": f"finsafe_sg_{digest[:20]}",
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "dimension": DIMENSION,
        "distance": "Cosine",
        "point_count": len(points),
        "link_only_references": len(manifest["references"]),
        "deployment_approved": False,
    }
    return index, points


def verify_collection(client, collection_name: str, points: list[dict]) -> None:
    """Round-trip the indexed points and compare vectors and full payloads."""
    from qdrant_client.models import Distance

    config = client.get_collection(collection_name).config.params.vectors
    require(
        getattr(config, "size", None) == DIMENSION
        and getattr(config, "distance", None) == Distance.COSINE,
        "Unexpected Qdrant vector configuration.",
    )
    require(
        client.count(collection_name=collection_name, exact=True).count == len(points),
        "Collection point count mismatch.",
    )
    expected = {point["id"]: point for point in points}
    records = client.retrieve(
        collection_name=collection_name,
        ids=list(expected),
        with_payload=True,
        with_vectors=True,
    )
    require({str(record.id) for record in records} == set(expected), "Point ID mismatch.")
    for record in records:
        original = expected[str(record.id)]
        require(record.payload == original["payload"], "Stored payload mismatch.")
        # Qdrant stores float32 and may normalize cosine vectors again.
        vector = record.vector
        require(isinstance(vector, list) and len(vector) == DIMENSION, "Stored vector dimension mismatch.")
        require(
            all(
                math.isclose(value, target, rel_tol=1e-5, abs_tol=1e-6)
                for value, target in zip(vector, original["vector"], strict=True)
            ),
            "Stored vector differs from its input.",
        )


def build_collection(client, collection_name: str, points: list[dict]) -> str:
    """Create a versioned collection, or verify it unchanged on repeated runs."""
    from qdrant_client.models import Distance, PointStruct, VectorParams

    if client.collection_exists(collection_name):
        verify_collection(client, collection_name, points)
        return "reused_verified"

    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=DIMENSION, distance=Distance.COSINE),
    )
    try:
        client.upsert(
            collection_name=collection_name,
            points=[PointStruct(**point) for point in points],
            wait=True,
        )
        verify_collection(client, collection_name, points)
    except Exception:
        # Remove only the collection this invocation just created; never touch
        # a pre-existing index. Interrupted processes can leave incomplete data.
        client.delete_collection(collection_name)
        raise
    return "created"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--registry", type=Path, default=DEFAULT_ROOT / "raw" / "singapore_sources.json",
    )
    parser.add_argument(
        "--documents", type=Path,
        default=DEFAULT_ROOT / "processed" / "singapore_documents.json",
    )
    parser.add_argument(
        "--chunks", type=Path, default=DEFAULT_ROOT / "processed" / "singapore_chunks.json",
    )
    parser.add_argument(
        "--embeddings", type=Path,
        default=DEFAULT_ROOT / "processed" / "singapore_embeddings.json",
    )
    parser.add_argument(
        "--db-path", type=Path, default=DEFAULT_ROOT / "index" / "qdrant",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    try:
        inputs = {
            args.registry.resolve(), args.documents.resolve(),
            args.chunks.resolve(), args.embeddings.resolve(),
        }
        require(args.output.resolve() not in inputs, "Output must not overwrite an input.")
        db_path = args.db_path.resolve()
        require(
            not any(path.is_relative_to(db_path) for path in inputs | {args.output.resolve()}),
            "Database directory must be separate from input and report files.",
        )
        index, points = load_index_inputs(
            args.embeddings, args.chunks, args.documents, args.registry,
        )
        from qdrant_client import QdrantClient

        client = QdrantClient(path=str(db_path))
        try:
            action = build_collection(client, index["collection_name"], points)
        finally:
            client.close()
        index["backend"] = "qdrant_local"
        index["qdrant_client_version"] = version("qdrant-client")
        write_processed_registry(index, args.output)
    except (OSError, ImportError, RegistryValidationError) as exc:
        parser.exit(1, f"Vector index build failed: {exc}\n")

    print(json.dumps({
        **index,
        "action": action,
        "database_path": str(args.db_path),
        "stored_payloads_verified": True,
        "stored_vectors_verified": True,
        "validation": "PASS",
        "output": str(args.output),
    }, indent=2))


if __name__ == "__main__":
    main()
