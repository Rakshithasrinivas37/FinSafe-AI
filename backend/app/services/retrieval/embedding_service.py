"""Generate local, normalized MiniLM embeddings for verified guidance chunks.

No user messages or link-only references are sent to the encoder by this
index-building command. Model download is a separate, explicit operation.
"""
import argparse
import hashlib
import json
import math
import os
import time
from importlib.metadata import version
from pathlib import Path

from backend.app.services.retrieval.document_chunker import (
    build_chunk_registry,
    verify_processed_registry,
)
from backend.app.services.retrieval.document_loader import (
    DEFAULT_ROOT,
    RegistryValidationError,
    require,
    unique_object,
    write_processed_registry,
)

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
WEIGHTS_SHA256 = "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"
DIMENSION = 384
MAX_TOKENS = 256
MODEL_FILES = (
    "config.json",
    "model.safetensors",
    "sentence_bert_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
)


def file_sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def resolve_model(*, download: bool = False) -> tuple[Path, dict]:
    """Only download when explicitly requested; verify the published weight hash."""
    # Set before importing Hugging Face libraries.
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    if not download:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    from huggingface_hub import snapshot_download

    snapshot = Path(snapshot_download(
        repo_id=MODEL_ID,
        revision=MODEL_REVISION,
        allow_patterns=list(MODEL_FILES),
        local_files_only=not download,
        token=False,
    ))
    require(snapshot.name == MODEL_REVISION, "Unexpected model snapshot revision.")
    require(
        all((snapshot / name).is_file() for name in MODEL_FILES),
        "Incomplete model snapshot. Run the explicit download step.",
    )
    hashes = {name: file_sha256(snapshot / name) for name in MODEL_FILES}
    require(hashes["model.safetensors"] == WEIGHTS_SHA256, "Model weight hash mismatch.")
    config = json.loads((snapshot / "sentence_bert_config.json").read_text())
    require(config.get("max_seq_length") == MAX_TOKENS, "Unexpected model token limit.")
    return snapshot, {
        "model_id": MODEL_ID,
        "revision": MODEL_REVISION,
        "dimension": DIMENSION,
        "max_tokens": MAX_TOKENS,
        "pooling": "attention_mask_mean",
        "normalization": "l2",
        "device": "cpu",
        "file_sha256": hashes,
    }


class LocalEmbeddingEncoder:
    """CPU encoder using the existing Transformers and PyTorch packages."""

    def __init__(self, snapshot: Path, threads: int = 2):
        require(threads > 0, "Thread count must be positive.")
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(threads)
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(snapshot), local_files_only=True, trust_remote_code=False,
        )
        self.model = AutoModel.from_pretrained(
            str(snapshot), local_files_only=True, trust_remote_code=False,
            use_safetensors=True,
        ).to("cpu").eval()
        require(
            self.model.config.hidden_size == DIMENSION,
            "Unexpected model embedding dimension.",
        )

    def encode(self, texts: list[str], batch_size: int = 8) -> list[dict]:
        """Encode text without silently truncating any content."""
        require(batch_size > 0, "Batch size must be positive.")
        require(
            bool(texts) and all(isinstance(text, str) and text.strip() for text in texts),
            "Encoder requires nonempty text.",
        )
        # Count real model tokens, including special tokens, before inference.
        tokenized = self.tokenizer(
            texts, padding=False, truncation=False, add_special_tokens=True,
            return_attention_mask=False, return_token_type_ids=False, verbose=False,
        )
        counts = [len(ids) for ids in tokenized["input_ids"]]
        require(
            all(0 < count <= MAX_TOKENS for count in counts),
            "Token limit exceeded; reduce chunk size and rebuild the manifest.",
        )
        results = []
        torch = self.torch

        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            inputs = self.tokenizer(
                batch, padding=True, truncation=False, return_tensors="pt",
            )
            with torch.inference_mode():
                token_vectors = self.model(**inputs).last_hidden_state
                mask = inputs["attention_mask"].unsqueeze(-1).to(token_vectors.dtype)
                # Padding tokens must not contribute to the average.
                pooled = (token_vectors * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
            for offset, vector in enumerate(normalized.tolist()):
                results.append({"token_count": counts[start + offset], "vector": vector})

        return results


def verify_chunk_manifest(chunk_path: Path, processed_path: Path, raw_path: Path) -> tuple[dict, str]:
    """Rebuild the expected chunks and reject stale or manipulated artifacts."""
    raw = chunk_path.read_bytes()
    try:
        actual = json.loads(raw, object_pairs_hook=unique_object)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise RegistryValidationError("Invalid chunk manifest JSON.") from exc

    require(isinstance(actual, dict), "Chunk manifest must be an object.")
    settings = actual.get("chunking")
    require(isinstance(settings, dict), "Missing chunk settings.")
    processed, processed_hash = verify_processed_registry(processed_path, raw_path)
    expected = build_chunk_registry(
        processed, processed_hash, settings.get("max_words"), settings.get("overlap_words"),
    )
    require(
        json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True),
        "Chunk manifest mismatch. Rerun document chunking.",
    )
    return expected, hashlib.sha256(raw).hexdigest()


def validate_embedding(result: dict) -> None:
    require(isinstance(result, dict), "Invalid embedding result.")
    count = result.get("token_count")
    require(
        isinstance(count, int) and not isinstance(count, bool) and 0 < count <= MAX_TOKENS,
        "Invalid token count.",
    )
    vector = result.get("vector")
    require(isinstance(vector, list) and len(vector) == DIMENSION, "Invalid vector dimension.")
    require(
        all(
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
            for value in vector
        ),
        "Vector contains non-finite or invalid values.",
    )
    require(
        math.isclose(math.hypot(*vector), 1.0, abs_tol=1e-5),
        "Embedding vector is not L2-normalized.",
    )


def build_embedding_registry(
    manifest: dict, manifest_sha256: str, encoder, model_metadata: dict,
) -> dict:
    """Embed only verified guidance texts; retain IDs for a later index join."""
    chunks = manifest["chunks"]
    require(bool(chunks), "No chunks available.")
    require(
        all(chunk["metadata"]["content_mode"] == "summary" for chunk in chunks),
        "Only guidance chunks may be embedded.",
    )
    require(
        len({chunk["chunk_id"] for chunk in chunks}) == len(chunks),
        "Duplicate chunk IDs.",
    )
    require(
        all(
            hashlib.sha256(chunk["text"].encode("utf-8")).hexdigest() == chunk["text_sha256"]
            for chunk in chunks
        ),
        "Chunk text digest mismatch.",
    )
    encoded = encoder.encode([chunk["text"] for chunk in chunks])
    require(len(encoded) == len(chunks), "Embedding count does not match chunk count.")

    rows = []
    for chunk, result in zip(chunks, encoded, strict=True):
        validate_embedding(result)
        rows.append({
            "chunk_id": chunk["chunk_id"],
            "document_id": chunk["document_id"],
            "text_sha256": chunk["text_sha256"],
            "token_count": result["token_count"],
            "vector": result["vector"],
        })
    return {
        "schema_version": "1.0",
        "registry_id": manifest["registry_id"],
        "jurisdiction": manifest["jurisdiction"],
        "source_sha256": manifest["source_sha256"],
        "chunk_manifest_sha256": manifest_sha256,
        "model": model_metadata,
        "embeddings": rows,
        "deployment_approved": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-model", action="store_true")
    parser.add_argument("--registry", type=Path, default=DEFAULT_ROOT / "raw" / "singapore_sources.json")
    parser.add_argument("--documents", type=Path, default=DEFAULT_ROOT / "processed" / "singapore_documents.json")
    parser.add_argument("--chunks", type=Path, default=DEFAULT_ROOT / "processed" / "singapore_chunks.json")
    parser.add_argument("--output", type=Path, help="Generated embedding JSON (replaced only after validation).")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()

    try:
        if args.download_model:
            require(args.output is None, "Download mode cannot generate embeddings.")
            snapshot, metadata = resolve_model(download=True)
            print(json.dumps({
                "snapshot": str(snapshot), "model": metadata,
                "knowledge_files_read": 0,
            }, indent=2))
            return

        require(args.threads > 0, "Thread count must be positive.")
        if args.output is not None:
            require(
                args.output.resolve() not in {
                    args.registry.resolve(), args.documents.resolve(), args.chunks.resolve(),
                },
                "Output must not overwrite an input file.",
            )
        manifest, digest = verify_chunk_manifest(args.chunks, args.documents, args.registry)
        snapshot, metadata = resolve_model()
        metadata["package_versions"] = {
            name: version(name) for name in ("torch", "transformers", "huggingface-hub", "safetensors")
        }
        encoder = LocalEmbeddingEncoder(snapshot, args.threads)
        started = time.perf_counter()
        result = build_embedding_registry(manifest, digest, encoder, metadata)
        elapsed = time.perf_counter() - started
        if args.output is not None:
            write_processed_registry(result, args.output)
    except (OSError, ImportError, RegistryValidationError) as exc:
        parser.exit(1, f"Embedding generation failed: {exc}\n")

    counts = [row["token_count"] for row in result["embeddings"]]
    print(json.dumps({
        "model": MODEL_ID,
        "revision": MODEL_REVISION,
        "device": "cpu",
        "guidance_embeddings": len(result["embeddings"]),
        "dimension": DIMENSION,
        "minimum_tokens": min(counts),
        "maximum_tokens": max(counts),
        "truncated_chunks": 0,
        "link_only_references_embedded": 0,
        "encoding_and_validation_seconds": round(elapsed, 5),
        "validation": "PASS",
        "output": str(args.output) if args.output is not None else None,
        "offline_model_loading": True,
        "deployment_approved": False,
    }, indent=2))


if __name__ == "__main__":
    main()
