"""Digest-pinned development catalog for the four Singapore pilot sources.

Candidate actions are AI-authored decompositions of the existing curated
sentences. They require human review before production use. Evidence quotes
are explicitly pinned complete sentences, not LLM-selected substrings.

Always call build_generation_context at the existing authorization boundary
before using these helpers. Validating public passage bytes does not establish
classification, routing, consent, or authorization to make a provider call.
This module performs no network calls and does not modify the runtime.
"""
import hashlib
import json
from dataclasses import dataclass
from types import MappingProxyType

from backend.app.schemas.atomic_guidance import (
    AtomicGeneratedDraft,
    ResolvedAtomicDraft,
    ResolvedAtomicRecommendation,
)
from backend.app.schemas.generated_guidance import MAX_ATOMIC_RECOMMENDATIONS

CATALOG_VERSION = "atomic_action_catalog_v1"
MAX_ATOMIC_DRAFT_BYTES = 16384


@dataclass(frozen=True)
class AtomicAction:
    action_id: str
    source_id: str
    canonical_action: str
    evidence_quote: str


@dataclass(frozen=True)
class CatalogEntry:
    passage_sha256: str
    actions: tuple[AtomicAction, ...]


PHISHING_QUOTE = "Avoid opening unsolicited links or sharing authentication secrets."
VERIFY_REQUEST_QUOTE = (
    "Check the request using contact details obtained independently from the organisation."
)
JOB_QUOTE = (
    "Verify the employer independently and avoid transferring money to obtain a job or unlock earnings."
)
GOVERNMENT_QUOTE = "Verify the identity by contacting the relevant agency independently."
INVESTMENT_QUOTE = (
    "Check regulatory status using MAS resources and independently confirm the identity "
    "of the firm and its representative."
)

# Stable action IDs are explicit: changing the order must not change identity.
# Digests pin exactly the same public summary bytes as the existing catalog.
ATOMIC_ACTION_CATALOG = MappingProxyType({
    "SG-001": CatalogEntry(
        "628079063930cf7119e35a24134509a982dee69868eaf45f1116b66b39de44d0",
        (
            AtomicAction("SG-001-A01", "SG-001", "Avoid opening unsolicited links.", PHISHING_QUOTE),
            AtomicAction("SG-001-A02", "SG-001", "Avoid sharing authentication secrets.", PHISHING_QUOTE),
            AtomicAction("SG-001-A03", "SG-001", VERIFY_REQUEST_QUOTE, VERIFY_REQUEST_QUOTE),
        ),
    ),
    "SG-002": CatalogEntry(
        "b8ab46ac46d3af533d9e55e66a708688d0f07c881139efdbb3e0cc5cb832aaf3",
        (
            AtomicAction("SG-002-A01", "SG-002", "Verify the employer independently.", JOB_QUOTE),
            AtomicAction(
                "SG-002-A02", "SG-002",
                "Avoid transferring money to obtain a job or unlock earnings.", JOB_QUOTE,
            ),
        ),
    ),
    "SG-004": CatalogEntry(
        "7243592c7a9279fba8c24e14580606036c9f486ac00c69569bad6d702a5ea805",
        (AtomicAction("SG-004-A01", "SG-004", GOVERNMENT_QUOTE, GOVERNMENT_QUOTE),),
    ),
    "SG-005": CatalogEntry(
        "165de2d00f126b7a97fb74f748863e516b5db607f2189e5f4bbd03343d57a35d",
        (
            AtomicAction(
                "SG-005-A01", "SG-005", "Check regulatory status using MAS resources.", INVESTMENT_QUOTE,
            ),
            AtomicAction(
                "SG-005-A02", "SG-005", "Independently confirm the identity of the firm.", INVESTMENT_QUOTE,
            ),
            AtomicAction(
                "SG-005-A03", "SG-005",
                "Independently confirm the identity of the firm's representative.", INVESTMENT_QUOTE,
            ),
        ),
    ),
})


class AtomicCatalogError(ValueError):
    """Missing, invalid, or unpinned candidate evidence."""


class AtomicDraftError(ValueError):
    """The model draft fails the structural action-ID contract."""


def build_atomic_candidates(context: dict) -> tuple[AtomicAction, ...]:
    """Bind candidates only to exact, previously authorized public passages."""
    if not isinstance(context, dict):
        raise AtomicCatalogError("invalid_context")
    sources = context.get("sources")
    if not isinstance(sources, list) or not sources:
        raise AtomicCatalogError("no_sources")
    if len(sources) > len(ATOMIC_ACTION_CATALOG):
        raise AtomicCatalogError("too_many_sources")

    entries = {}
    for source in sources:
        if not isinstance(source, dict) or set(source) != {"source_id", "passage"}:
            raise AtomicCatalogError("invalid_source_structure")
        source_id, passage = source["source_id"], source["passage"]
        if not isinstance(source_id, str) or source_id not in ATOMIC_ACTION_CATALOG:
            raise AtomicCatalogError("unknown_source")
        if source_id in entries:
            raise AtomicCatalogError("duplicate_source")
        if not isinstance(passage, str):
            raise AtomicCatalogError("invalid_passage")
        entry = ATOMIC_ACTION_CATALOG[source_id]
        if hashlib.sha256(passage.encode("utf-8")).hexdigest() != entry.passage_sha256:
            raise AtomicCatalogError("source_digest_mismatch")
        for action in entry.actions:
            # Exact approved whole-sentence string, not arbitrary substring
            # selection. The pinned digest ensures the source is unchanged.
            if action.source_id != source_id or not action.action_id.startswith(source_id + "-"):
                raise AtomicCatalogError("catalog_source_mismatch")
            if not action.evidence_quote or action.evidence_quote not in passage:
                raise AtomicCatalogError("catalog_evidence_missing")
        entries[source_id] = entry

    candidates = tuple(
        action for source_id in sorted(entries) for action in entries[source_id].actions
    )
    if not candidates or len(candidates) > MAX_ATOMIC_RECOMMENDATIONS:
        raise AtomicCatalogError("candidate_count_out_of_bounds")
    if len({action.action_id for action in candidates}) != len(candidates):
        raise AtomicCatalogError("duplicate_catalog_action")
    return candidates


def build_atomic_generation_payload(context: dict) -> dict:
    """Minimal public candidate data; do not send arbitrary context or metadata."""
    return {
        "catalog_version": CATALOG_VERSION,
        "candidates": [
            {
                "action_id": candidate.action_id,
                "canonical_action": candidate.canonical_action,
                "evidence_quote": candidate.evidence_quote,
            }
            for candidate in build_atomic_candidates(context)
        ],
    }


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise AtomicDraftError("duplicate_json_key")
        result[key] = value
    return result


def parse_atomic_draft(content: str) -> AtomicGeneratedDraft:
    """Parse bounded JSON with strict fields and no duplicate keys."""
    if not isinstance(content, str) or not content.strip():
        raise AtomicDraftError("empty_content")
    if len(content.encode("utf-8")) > MAX_ATOMIC_DRAFT_BYTES:
        raise AtomicDraftError("draft_size_exceeded")
    try:
        json.loads(content, object_pairs_hook=_unique_object)
        return AtomicGeneratedDraft.model_validate_json(content)
    except AtomicDraftError:
        raise
    except (ValueError, TypeError):
        raise AtomicDraftError("draft_schema_rejected") from None


def resolve_atomic_draft(draft: AtomicGeneratedDraft, context: dict) -> ResolvedAtomicDraft:
    """Require exact action coverage and bind trusted citations server-side.

    This checks structure and evidence provenance only. A paraphrase could
    still contradict its source, merge actions, or add timing or specificity.
    NLI and fidelity evaluation remain necessary.
    """
    candidates = build_atomic_candidates(context)
    allowed = {candidate.action_id: candidate for candidate in candidates}
    proposed = {}
    normalized_actions = set()

    for item in draft.recommendations:
        if item.action_id not in allowed:
            raise AtomicDraftError("unknown_action_id")
        if item.action_id in proposed:
            raise AtomicDraftError("duplicate_action_id")
        normalized = " ".join(item.action.casefold().split())
        if normalized in normalized_actions:
            raise AtomicDraftError("duplicate_action_text")
        normalized_actions.add(normalized)
        proposed[item.action_id] = item.action

    if set(proposed) != set(allowed):
        raise AtomicDraftError("missing_action_ids")

    return ResolvedAtomicDraft(recommendations=tuple(
        ResolvedAtomicRecommendation(
            action_id=candidate.action_id,
            action=proposed[candidate.action_id],
            source_id=candidate.source_id,
            evidence_quote=candidate.evidence_quote,
        )
        for candidate in candidates
    ))
