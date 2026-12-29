"""Build citation-ready chunks from the validated Singapore pilot registry.

Word windows preserve the original document text and character offsets.
This stage is offline. It does not tokenize for a particular embedding model.
"""
import argparse
import copy
import hashlib
import json
import re
from pathlib import Path

from backend.app.services.retrieval.document_loader import (
    DEFAULT_ROOT,
    RegistryValidationError,
    load_knowledge_registry,
    require,
    unique_object,
    write_processed_registry,
)

DEFAULT_MAX_WORDS = 100
DEFAULT_OVERLAP_WORDS = 20


def verify_processed_registry(processed_path: Path, raw_path: Path) -> tuple[dict, str]:
    """Verify the processed artifact against a fresh local registry load."""
    raw = processed_path.read_bytes()
    try:
        actual = json.loads(raw, object_pairs_hook=unique_object)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise RegistryValidationError("Invalid processed JSON.") from exc
    expected = load_knowledge_registry(raw_path)
    require(
        json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True),
        "Processed registry mismatch. Rerun document ingestion.",
    )
    return expected, hashlib.sha256(raw).hexdigest()


def validate_chunk_config(max_words: int, overlap_words: int) -> None:
    require(
        isinstance(max_words, int) and not isinstance(max_words, bool) and max_words > 0,
        "Maximum words must be a positive integer.",
    )
    require(
        isinstance(overlap_words, int) and not isinstance(overlap_words, bool)
        and 0 <= overlap_words < max_words,
        "Overlap must be nonnegative and smaller than maximum words.",
    )


def split_text(
    text: str,
    max_words: int = DEFAULT_MAX_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
) -> list[dict]:
    """Split into overlapping word windows, preserving exact text slices."""
    validate_chunk_config(max_words, overlap_words)
    require(isinstance(text, str) and bool(text.strip()), "Document text must not be blank.")
    words = list(re.finditer(r"\S+", text))
    chunks = []
    start = 0

    while start < len(words):
        end = min(start + max_words, len(words))
        start_char = words[start].start()
        end_char = words[end - 1].end()
        chunks.append({
            "text": text[start_char:end_char],
            "start_char": start_char,
            "end_char": end_char,
            "word_count": end - start,
        })
        if end == len(words):
            break
        # Always make progress, retaining the configured trailing-word overlap.
        start = end - overlap_words

    return chunks


def build_chunk_registry(
    processed: dict,
    processed_sha256: str,
    max_words: int = DEFAULT_MAX_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
) -> dict:
    """Build a deterministic manifest from a verified processed registry."""
    validate_chunk_config(max_words, overlap_words)
    chunks = []
    for document in processed["documents"]:
        document_id = document["document_id"]
        metadata = document["metadata"]
        require(metadata["content_mode"] == "summary", "Only guidance may be chunked.")
        require(document_id == metadata["source_id"], "Document source ID mismatch.")
        for index, window in enumerate(
            split_text(document["text"], max_words, overlap_words), start=1,
        ):
            digest = hashlib.sha256(window["text"].encode("utf-8")).hexdigest()
            chunks.append({
                "chunk_id": f"{document_id}-{index:04d}-{digest[:12]}",
                "document_id": document_id,
                "chunk_index": index,
                **window,
                "text_sha256": digest,
                "metadata": copy.deepcopy(metadata),
            })

    require(bool(chunks), "No guidance chunks generated.")
    require(
        len({chunk["chunk_id"] for chunk in chunks}) == len(chunks),
        "Duplicate chunk IDs.",
    )
    return {
        "schema_version": "1.0",
        "registry_id": processed["registry_id"],
        "jurisdiction": processed["jurisdiction"],
        "reviewed_on": processed["reviewed_on"],
        "review_method": processed["review_method"],
        "content_policy": copy.deepcopy(processed["content_policy"]),
        "source_sha256": processed["source_sha256"],
        "processed_sha256": processed_sha256,
        "chunking": {
            "strategy": "word_window_v1",
            "max_words": max_words,
            "overlap_words": overlap_words,
            "offset_unit": "python_string_character",
        },
        "chunks": chunks,
        "references": copy.deepcopy(processed["references"]),
        "deployment_approved": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path,
        default=DEFAULT_ROOT / "processed" / "singapore_documents.json",
    )
    parser.add_argument(
        "--registry", type=Path,
        default=DEFAULT_ROOT / "raw" / "singapore_sources.json",
    )
    parser.add_argument("--max-words", type=int, default=DEFAULT_MAX_WORDS)
    parser.add_argument("--overlap-words", type=int, default=DEFAULT_OVERLAP_WORDS)
    parser.add_argument(
        "--output", type=Path,
        help="Optional generated JSON path. Existing generated output is replaced.",
    )
    args = parser.parse_args()

    try:
        if args.output is not None:
            require(
                args.output.resolve() not in {args.input.resolve(), args.registry.resolve()},
                "Output must not overwrite either input.",
            )
        processed, digest = verify_processed_registry(args.input, args.registry)
        manifest = build_chunk_registry(
            processed, digest, args.max_words, args.overlap_words,
        )
        if args.output is not None:
            write_processed_registry(manifest, args.output)
    except (OSError, RegistryValidationError) as exc:
        parser.exit(1, f"Document chunking failed: {exc}\n")

    word_counts = [chunk["word_count"] for chunk in manifest["chunks"]]
    print(json.dumps({
        "registry_id": manifest["registry_id"],
        "guidance_documents": len(processed["documents"]),
        "chunks": len(manifest["chunks"]),
        "link_only_references": len(manifest["references"]),
        "chunking": manifest["chunking"],
        "minimum_chunk_words": min(word_counts),
        "maximum_chunk_words": max(word_counts),
        "validation": "PASS",
        "output": str(args.output) if args.output is not None else None,
        "external_requests": 0,
        "deployment_approved": False,
    }, indent=2))


if __name__ == "__main__":
    main()
