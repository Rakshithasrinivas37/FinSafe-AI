"""Pilot semantic retrieval from the verified local Singapore vector index.

The public CLI is for synthetic, non-confidential diagnostic queries. A future
application caller must construct its query from privacy-screened evidence or
controlled classification labels, not forward an original message.
"""
import argparse
import hashlib
import json
import math
import time
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

from backend.app.services.retrieval.document_loader import (
    DEFAULT_ROOT,
    RegistryValidationError,
    require,
    unique_object,
)
from backend.app.services.retrieval.embedding_service import (
    LocalEmbeddingEncoder,
    resolve_model,
    validate_embedding,
)
from backend.app.services.retrieval.vector_store import (
    load_index_inputs,
    verify_collection,
)

SUPPORTED_JURISDICTION = "Singapore"
DEFAULT_TOP_K = 3
MAX_TOP_K = 10


def validate_search_settings(top_k: int, min_score: float | None) -> None:
    require(
        isinstance(top_k, int) and not isinstance(top_k, bool)
        and 1 <= top_k <= MAX_TOP_K,
        "Top-k must be between 1 and 10.",
    )
    require(
        min_score is None or (
            isinstance(min_score, (int, float)) and not isinstance(min_score, bool)
            and math.isfinite(min_score) and -1 <= min_score <= 1
        ),
        "Minimum cosine score must be between -1 and 1.",
    )


def result_envelope(
    jurisdiction: str, top_k: int, min_score: float | None,
    status: str, results: list[dict],
) -> dict:
    return {
        "status": status,
        "jurisdiction": jurisdiction,
        "top_k": top_k,
        "minimum_score": min_score,
        "retrieval_count": len(results),
        "results": results,
        "relevance_threshold_calibrated": False,
        "deployment_approved": False,
    }


class LocalGuidanceRetriever:
    """Reuse a verified collection and the same local embedding encoder."""

    def __init__(self, client, encoder, index: dict, points: list[dict]):
        self.client = client
        self.encoder = encoder
        self.index = index
        self.points = {point["id"]: point for point in points}

    def _query_points(
        self, vector: list[float], jurisdiction: str,
        limit: int, min_score: float | None,
    ) -> list:
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        response = self.client.query_points(
            collection_name=self.index["collection_name"],
            query=vector,
            query_filter=Filter(must=[
                FieldCondition(
                    key="jurisdiction", match=MatchValue(value=jurisdiction),
                ),
                FieldCondition(
                    key="content_mode", match=MatchValue(value="summary"),
                ),
            ]),
            limit=limit,
            score_threshold=min_score,
            with_payload=True,
            with_vectors=False,
        )
        return response.points

    def retrieve(
        self, query: str, jurisdiction: str,
        top_k: int = DEFAULT_TOP_K, min_score: float | None = None,
    ) -> dict:
        """Return ranked evidence candidates, never a fraud or relevance verdict."""
        validate_search_settings(top_k, min_score)
        require(isinstance(query, str) and bool(query.strip()), "Query must not be blank.")
        require(isinstance(jurisdiction, str), "Jurisdiction must be a string.")
        if jurisdiction != SUPPORTED_JURISDICTION:
            return result_envelope(jurisdiction, top_k, min_score, "unsupported_jurisdiction", [])

        encoded = self.encoder.encode([query.strip()])
        require(len(encoded) == 1, "Query embedding count mismatch.")
        validate_embedding(encoded[0])
        limit = min(top_k, len(self.points))
        require(limit > 0, "No verified points available.")
        hits = self._query_points(encoded[0]["vector"], jurisdiction, limit, min_score)
        require(len(hits) <= limit, "Unexpected retrieval result count.")

        results = []
        seen = set()
        for hit in hits:
            point_id = str(hit.id)
            require(point_id in self.points and point_id not in seen, "Unknown or duplicate result ID.")
            original = self.points[point_id]["payload"]
            require(hit.payload == original, "Retrieved payload does not match verified evidence.")
            require(
                original["jurisdiction"] == jurisdiction and original["content_mode"] == "summary",
                "Retrieved evidence is outside the requested scope.",
            )
            score = hit.score
            require(
                isinstance(score, (float, int)) and not isinstance(score, bool)
                and math.isfinite(score) and -1.000001 <= score <= 1.000001,
                "Invalid cosine score.",
            )
            if min_score is not None:
                require(score >= min_score, "Retrieved score below requested threshold.")
            seen.add(point_id)
            results.append({
                "chunk_id": original["chunk_id"],
                "source_id": original["source_id"],
                "title": original["title"],
                "publisher": original["publisher"],
                "url": original["url"],
                "topics": original["topics"],
                "jurisdiction": original["jurisdiction"],
                "text": original["text"],
                "score": float(score),
            })
        results.sort(key=lambda item: (-item["score"], item["chunk_id"]))
        return result_envelope(
            jurisdiction, top_k, min_score,
            "ranked_candidates" if results else "no_match", results,
        )


def read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_bytes(), object_pairs_hook=unique_object)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise RegistryValidationError("Invalid retrieval artifact JSON.") from exc
    require(isinstance(data, dict), "Retrieval artifact must be an object.")
    return data


def verify_index_report(actual: dict, expected: dict, client_version: str) -> None:
    required = {
        **expected,
        "backend": "qdrant_local",
        "qdrant_client_version": client_version,
    }
    require(
        json.dumps(actual, sort_keys=True) == json.dumps(required, sort_keys=True),
        "Vector index report mismatch. Rebuild or verify the index.",
    )


@contextmanager
def open_local_retriever(
    root: Path = DEFAULT_ROOT, db_path: Path | None = None, threads: int = 2,
):
    """Open only an existing validated index; close the database on exit."""
    processed = root / "processed"
    embedding_path = processed / "singapore_embeddings.json"
    index, points = load_index_inputs(
        embedding_path,
        processed / "singapore_chunks.json",
        processed / "singapore_documents.json",
        root / "raw" / "singapore_sources.json",
    )
    verify_index_report(
        read_json(processed / "singapore_vector_index.json"), index,
        version("qdrant-client"),
    )
    # Compare every locally loaded model file with the embedding build metadata.
    embedding_raw = embedding_path.read_bytes()
    require(
        hashlib.sha256(embedding_raw).hexdigest() == index["embedding_manifest_sha256"],
        "Embedding artifact changed during verification.",
    )
    built_model = json.loads(embedding_raw)["model"]
    snapshot, model_metadata = resolve_model()
    require(
        model_metadata["file_sha256"] == built_model["file_sha256"],
        "Query model files differ from the indexing model files.",
    )
    storage = db_path if db_path is not None else root / "index" / "qdrant"
    require(storage.is_dir(), "Local vector database not found. Build it first.")

    from qdrant_client import QdrantClient

    client = QdrantClient(path=str(storage.resolve()))
    try:
        require(client.collection_exists(index["collection_name"]), "Expected collection not found.")
        verify_collection(client, index["collection_name"], points)
        encoder = LocalEmbeddingEncoder(snapshot, threads)
        yield LocalGuidanceRetriever(client, encoder, index, points)
    finally:
        client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", required=True, help="Synthetic, non-confidential diagnostic query.")
    parser.add_argument("--jurisdiction", default=SUPPORTED_JURISDICTION)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--min-score", type=float, default=None)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--db-path", type=Path)
    args = parser.parse_args()
    try:
        validate_search_settings(args.top_k, args.min_score)
        require(bool(args.query.strip()), "Query must not be blank.")
        require(args.threads > 0, "Thread count must be positive.")
        if args.jurisdiction != SUPPORTED_JURISDICTION:
            result = result_envelope(
                args.jurisdiction, args.top_k, args.min_score,
                "unsupported_jurisdiction", [],
            )
        else:
            with open_local_retriever(args.root, args.db_path, args.threads) as retriever:
                started = time.perf_counter()
                result = retriever.retrieve(
                    args.query, args.jurisdiction, args.top_k, args.min_score,
                )
                result["retrieval_seconds"] = round(time.perf_counter() - started, 5)
    except (OSError, ImportError, RegistryValidationError) as exc:
        parser.exit(1, f"Retrieval failed: {exc}\n")

    # Deliberately omit the query text and vector from diagnostics.
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
