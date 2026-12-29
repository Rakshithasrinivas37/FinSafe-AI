"""Validate and preprocess a curated, local Singapore knowledge registry.

This module does not crawl websites, verify licensing, call models or contact
external services. Only independently authored pilot summaries become documents.
"""
import argparse
import hashlib
import json
import re
import tempfile
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

DEFAULT_ROOT = Path(__file__).resolve().parents[3] / "data" / "knowledge_base"
PUBLISHER_HOSTS = {
    "ScamShield": {"www.scamshield.gov.sg"},
    "MoneySense": {"www.moneysense.gov.sg"},
    "Monetary Authority of Singapore": {"www.mas.gov.sg", "eservices.mas.gov.sg"},
}
# These live resources must not become guidance documents.
LINK_ONLY_URLS = {
    "https://www.scamshield.gov.sg/check-for-scams",
    "https://www.scamshield.gov.sg/bank-s-anti-scam-hotline",
    "https://eservices.mas.gov.sg/fid",
    "https://www.mas.gov.sg/investor-alert-list",
}
REGISTRY_FIELDS = {
    "schema_version", "registry_id", "jurisdiction", "reviewed_on",
    "review_method", "content_policy", "sources",
}
SOURCE_FIELDS = {
    "source_id", "jurisdiction", "language", "publisher", "title", "url",
    "topics", "reviewed_on", "content_mode", "summary",
}
POLICY_FIELDS = {"summary", "link_only", "refresh_policy", "usage_limit"}


class RegistryValidationError(ValueError):
    """Raised when the curated knowledge registry cannot be safely ingested."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RegistryValidationError(message)


def unique_object(pairs: list[tuple]) -> dict:
    """Reject duplicate JSON keys instead of silently accepting the last value."""
    result = {}
    for key, value in pairs:
        require(key not in result, "Duplicate JSON key.")
        result[key] = value
    return result


def validate_fields(value: object, expected: set[str], label: str) -> None:
    require(isinstance(value, dict), f"{label} must be an object.")
    require(set(value) == expected, f"{label} contains missing or unknown fields.")


def clean_text(value: object, label: str) -> str:
    """Normalize whitespace without rewriting facts or changing the language."""
    require(isinstance(value, str), f"{label} must be a string.")
    cleaned = " ".join(value.split())
    require(bool(cleaned), f"{label} must not be blank.")
    return cleaned


def parse_review_date(value: object) -> date:
    require(
        isinstance(value, str) and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value)
        is not None,
        "Review date must have YYYY-MM-DD format.",
    )
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise RegistryValidationError("Invalid review date.") from exc


def validate_url(url: object, publisher: str) -> str:
    """Return a canonical URL for duplicate checks; never fetch the URL."""
    require(isinstance(url, str), "Source URL must be a string.")
    require(
        re.fullmatch(r"https://[a-z0-9.-]+(?:/[A-Za-z0-9._~/-]*)?", url) is not None,
        "Source URL must be plain HTTPS without credentials, query or fragment.",
    )
    parsed = urlsplit(url)
    allowed = PUBLISHER_HOSTS.get(publisher, set())
    require(parsed.netloc in allowed, "Source domain does not match its publisher.")
    require(
        not {".", ".."}.intersection(parsed.path.split("/")),
        "Source URL contains a relative path segment.",
    )
    return url.rstrip("/")


def load_knowledge_registry(path: Path) -> dict:
    """Return validated guidance documents and non-indexable references.

    Raises RegistryValidationError for invalid content. The source file is
    never modified; no partially processed registry is returned.
    """
    raw = path.read_bytes()
    try:
        registry = json.loads(raw, object_pairs_hook=unique_object)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise RegistryValidationError("Registry is not valid JSON.") from exc

    validate_fields(registry, REGISTRY_FIELDS, "Registry")
    require(registry["schema_version"] == "1.0", "Unsupported schema version.")
    require(registry["jurisdiction"] == "Singapore", "Unsupported jurisdiction.")
    registry_id = clean_text(registry["registry_id"], "Registry ID")
    registry_date = parse_review_date(registry["reviewed_on"])
    review_method = clean_text(registry["review_method"], "Review method")
    validate_fields(registry["content_policy"], POLICY_FIELDS, "Content policy")
    policy = {
        key: clean_text(value, key)
        for key, value in registry["content_policy"].items()
    }
    sources = registry["sources"]
    require(isinstance(sources, list) and bool(sources), "Sources must be a nonempty list.")

    seen_ids: set[str] = set()
    seen_urls: set[str] = set()
    seen_texts: set[str] = set()
    documents: list[dict] = []
    references: list[dict] = []

    for source in sources:
        validate_fields(source, SOURCE_FIELDS, "Source")
        source_id = source["source_id"]
        require(
            isinstance(source_id, str) and re.fullmatch(r"SG-[0-9]{3,}", source_id)
            is not None,
            "Invalid Singapore source ID.",
        )
        require(source_id not in seen_ids, "Duplicate source ID.")
        require(source["jurisdiction"] == registry["jurisdiction"], "Jurisdiction mismatch.")
        require(source["language"] == "en", "Unsupported source language.")
        require(
            parse_review_date(source["reviewed_on"]) <= registry_date,
            "Source review is newer than the registry review.",
        )
        publisher = clean_text(source["publisher"], "Publisher")
        canonical_url = validate_url(source["url"], publisher)
        require(canonical_url not in seen_urls, "Duplicate source URL.")
        mode = source["content_mode"]
        require(mode in ("summary", "link_only"), "Unsupported content mode.")
        require(
            canonical_url not in LINK_ONLY_URLS or mode == "link_only",
            "A live reference cannot be indexed as guidance.",
        )
        topics = source["topics"]
        require(
            isinstance(topics, list) and bool(topics)
            and all(
                isinstance(topic, str)
                and re.fullmatch(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*", topic) is not None
                for topic in topics
            ),
            "Invalid topic labels.",
        )
        require(len(topics) == len(set(topics)), "Duplicate topic labels.")
        summary = clean_text(source["summary"], "Summary")
        metadata = {
            "source_id": source_id,
            "jurisdiction": source["jurisdiction"],
            "language": source["language"],
            "publisher": publisher,
            "title": clean_text(source["title"], "Title"),
            "url": source["url"],
            "topics": list(topics),
            "reviewed_on": source["reviewed_on"],
            "content_mode": mode,
        }
        if mode == "summary":
            normalized = summary.casefold()
            require(normalized not in seen_texts, "Duplicate guidance text.")
            seen_texts.add(normalized)
            documents.append({
                "document_id": source_id,
                "text": summary,
                "metadata": metadata,
            })
        else:
            references.append({
                "description": summary,
                "metadata": metadata,
            })

        seen_ids.add(source_id)
        seen_urls.add(canonical_url)

    require(bool(documents), "Registry has no guidance documents.")
    return {
        "schema_version": "1.0",
        "registry_id": registry_id,
        "jurisdiction": registry["jurisdiction"],
        "reviewed_on": registry["reviewed_on"],
        "review_method": review_method,
        "content_policy": policy,
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "documents": documents,
        "references": references,
        "deployment_approved": False,
    }


def write_processed_registry(data: dict, path: Path) -> None:
    """Atomically replace only the specified generated output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(data, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path,
        default=DEFAULT_ROOT / "raw" / "singapore_sources.json",
    )
    parser.add_argument(
        "--output", type=Path,
        help="Optional processed JSON path. Replaces an existing generated output.",
    )
    args = parser.parse_args()
    try:
        if args.output is not None:
            require(
                args.input.resolve() != args.output.resolve(),
                "Output must not overwrite the source registry.",
            )
        data = load_knowledge_registry(args.input)
        if args.output is not None:
            write_processed_registry(data, args.output)
    except (OSError, RegistryValidationError) as exc:
        parser.exit(1, f"Knowledge ingestion failed: {exc}\n")

    print(json.dumps({
        "registry_id": data["registry_id"],
        "source_sha256": data["source_sha256"],
        "sources": len(data["documents"]) + len(data["references"]),
        "guidance_documents": len(data["documents"]),
        "link_only_references": len(data["references"]),
        "validation": "PASS",
        "output": str(args.output) if args.output is not None else None,
        "external_requests": 0,
        "deployment_approved": data["deployment_approved"],
    }, indent=2))


if __name__ == "__main__":
    main()
