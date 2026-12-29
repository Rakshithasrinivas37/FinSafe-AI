"""Fail-closed integrity gate for human-reviewed atomic content.

No network, model calls, runtime wiring, or inferred production approval.
The reviewed manifest digest is pinned in code as a trusted release input.
Changing approval decisions or source metadata requires a reviewed new pin.
"""
import hashlib
import json
from collections import Counter
from pathlib import Path

from backend.app.schemas.atomic_approval import AtomicApprovalManifest
from backend.app.schemas.grounded_guidance import GroundedGuidance
from backend.app.services.retrieval.atomic_action_catalog import (
    ATOMIC_ACTION_CATALOG,
    CATALOG_VERSION,
    AtomicAction,
    build_atomic_candidates,
)

BACKEND_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_APPROVAL_PATH = BACKEND_ROOT / "data/knowledge_base/atomic_action_approval_v1.json"
EXPECTED_MANIFEST_SHA256 = "1ca7e7445626d9a471cfc1c2f1a8df6ada23c040dd7312ee93d2cd0778bfcd8f"
MAX_MANIFEST_BYTES = 65536


class AtomicApprovalError(ValueError):
    """Approval integrity or completeness failed; do not return affected advice."""


def canonical_sha256(value) -> str:
    encoded = json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise AtomicApprovalError("duplicate_json_key")
        result[key] = value
    return result


def _require_pinned_manifest(manifest: AtomicApprovalManifest) -> None:
    if canonical_sha256(manifest.model_dump(mode="json")) != EXPECTED_MANIFEST_SHA256:
        raise AtomicApprovalError("approval_manifest_digest_mismatch")


def validate_manifest(manifest: AtomicApprovalManifest) -> None:
    """Check release identity, all catalog action bindings, and count consistency."""
    _require_pinned_manifest(manifest)
    sources = {source.source_id: source for source in manifest.sources}
    actions = {action.action_id: action for action in manifest.actions}
    if len(sources) != len(manifest.sources) or set(sources) != set(ATOMIC_ACTION_CATALOG):
        raise AtomicApprovalError("approval_source_coverage_mismatch")
    if len(actions) != len(manifest.actions):
        raise AtomicApprovalError("duplicate_approval_action")
    if manifest.catalog_version != CATALOG_VERSION:
        raise AtomicApprovalError("approval_catalog_version_mismatch")

    expected_bindings = []
    expected_ids = set()
    for source_id in sorted(ATOMIC_ACTION_CATALOG):
        entry = ATOMIC_ACTION_CATALOG[source_id]
        if sources[source_id].source_sha256 != entry.passage_sha256:
            raise AtomicApprovalError("approval_source_digest_mismatch")
        for candidate in entry.actions:
            expected_ids.add(candidate.action_id)
            approved = actions.get(candidate.action_id)
            if approved is None:
                raise AtomicApprovalError("missing_approval_action")
            binding = {
                "catalog_version": CATALOG_VERSION,
                "action_id": candidate.action_id,
                "source_id": source_id,
                "source_sha256": entry.passage_sha256,
                "canonical_action": candidate.canonical_action,
                "evidence_quote": candidate.evidence_quote,
            }
            expected_hash = canonical_sha256(binding)
            if (
                approved.action_binding_sha256 != expected_hash
                or any(getattr(approved, key) != value for key, value in binding.items()
                       if key != "catalog_version")
            ):
                raise AtomicApprovalError("approval_action_binding_mismatch")
            expected_bindings.append(expected_hash)
    if set(actions) != expected_ids:
        raise AtomicApprovalError("unknown_approval_action")
    if manifest.catalog_binding_sha256 != canonical_sha256(expected_bindings):
        raise AtomicApprovalError("approval_catalog_binding_mismatch")

    counts = Counter(action.review_status for action in manifest.actions)
    summary = manifest.summary
    if (
        summary.approved_actions != counts["approved"]
        or summary.rejected_actions != counts["rejected"]
        or summary.needs_revision_actions != counts["needs_revision"]
        or summary.pending_actions != counts["pending"]
        or summary.reviewed_actions != len(actions) - counts["pending"]
    ):
        raise AtomicApprovalError("approval_summary_mismatch")


def load_approval_manifest(path: Path = DEFAULT_APPROVAL_PATH) -> AtomicApprovalManifest:
    """Read a bounded, duplicate-key-free trusted local manifest."""
    try:
        with path.open("rb") as handle:
            raw = handle.read(MAX_MANIFEST_BYTES + 1)
    except OSError:
        raise AtomicApprovalError("approval_manifest_unavailable") from None
    if len(raw) > MAX_MANIFEST_BYTES:
        raise AtomicApprovalError("approval_manifest_size_exceeded")
    try:
        data = json.loads(raw, object_pairs_hook=_unique_object)
        if canonical_sha256(data) != EXPECTED_MANIFEST_SHA256:
            raise AtomicApprovalError("approval_manifest_digest_mismatch")
        manifest = AtomicApprovalManifest.model_validate_json(raw)
    except AtomicApprovalError:
        raise
    except (ValueError, TypeError):
        raise AtomicApprovalError("approval_manifest_invalid") from None
    validate_manifest(manifest)
    return manifest


def resolve_approved_candidates(
    *,
    context: dict,
    baseline: GroundedGuidance,
    manifest: AtomicApprovalManifest,
) -> tuple[AtomicAction, ...]:
    """Resolve only reviewed candidates with matching context and source metadata.

    Caller must first authorize classification, jurisdiction and retrieval using
    the existing build_generation_context boundary. This helper enforces the
    content gate, not classification or overall production authorization.
    The whole routed candidate set is withheld if any candidate is unapproved.
    """
    validate_manifest(manifest)
    if (
        not isinstance(context, dict)
        or baseline.status not in ("available", "partial")
        or baseline.jurisdiction != manifest.jurisdiction
        or context.get("jurisdiction") != manifest.jurisdiction
    ):
        raise AtomicApprovalError("approval_baseline_unavailable")
    try:
        candidates = build_atomic_candidates(context)
    except (ValueError, TypeError, KeyError):
        raise AtomicApprovalError("approval_context_rejected") from None

    passages = {source["source_id"]: source["passage"] for source in context["sources"]}
    citations = {citation.source_id: citation for citation in baseline.citations}
    if len(citations) != len(baseline.citations) or set(citations) != set(passages):
        raise AtomicApprovalError("approval_citation_coverage_mismatch")
    sources = {source.source_id: source for source in manifest.sources}
    by_id = {action.action_id: action for action in manifest.actions}

    for source_id, citation in citations.items():
        approved_source = sources[source_id]
        if (
            citation.jurisdiction != manifest.jurisdiction
            or citation.summary != passages[source_id]
            or citation.text_sha256 != approved_source.source_sha256
            or citation.content_kind != approved_source.content_kind
            or citation.title != approved_source.title
            or citation.publisher != approved_source.publisher
            or citation.url != approved_source.url
        ):
            raise AtomicApprovalError("approval_citation_metadata_mismatch")
    for candidate in candidates:
        if by_id[candidate.action_id].review_status != "approved":
            raise AtomicApprovalError("action_not_human_approved")
    return candidates
