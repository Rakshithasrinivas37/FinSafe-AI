"""Deterministic adapter over existing authorized local guidance.

The caller obtains a baseline using the existing injection/routing/retrieval
boundary. This adapter rechecks routing and approval before resolving canonical
actions. It never calls an LLM or an NLI model and is not wired to the live API.
"""
import logging
from pathlib import Path

from backend.app.schemas.deterministic_atomic_guidance import (
    ApprovedAtomicRecommendation,
    DeterministicAtomicGuidance,
)
from backend.app.schemas.financial_classification import Classification, ScamType
from backend.app.schemas.grounded_guidance import GroundedGuidance
from backend.app.services.retrieval.atomic_approval_service import (
    DEFAULT_APPROVAL_PATH,
    AtomicApprovalError,
    canonical_sha256,
    load_approval_manifest,
    resolve_approved_candidates,
)
from backend.app.services.retrieval.generative_guidance_service import (
    build_generation_context,
)
from backend.app.services.retrieval.grounded_guidance_service import LIMITATIONS

logger = logging.getLogger(__name__)

APPROVAL_LIMITATION = (
    "Recommendations are exact human-reviewed catalog actions. "
    "The service does not recheck live source pages or establish fraud or legitimacy."
)


def unavailable_atomic_guidance(baseline: GroundedGuidance, *, reason: str) -> DeterministicAtomicGuidance:
    """Never return the earlier compound baseline as a bypass of the approval gate."""
    return DeterministicAtomicGuidance(
        status="unavailable",
        reason=reason,
        jurisdiction=baseline.jurisdiction,
        routing_status=baseline.routing_status,
        unmapped_scam_types=baseline.unmapped_scam_types,
        limitations=LIMITATIONS + ("No approved atomic guidance is available for this result.",),
    )


def generate_deterministic_atomic_guidance(
    *,
    classification: Classification,
    classification_status: str,
    scam_types: tuple[ScamType, ...],
    baseline: GroundedGuidance,
    approval_path: Path = DEFAULT_APPROVAL_PATH,
) -> DeterministicAtomicGuidance:
    """Resolve a validated baseline to approved exact text, or withhold all actions."""
    if baseline.status == "unavailable":
        return unavailable_atomic_guidance(baseline, reason=baseline.reason)

    try:
        # Same authorization boundary as V2/V3, but no provider request.
        context = build_generation_context(
            classification=classification,
            classification_status=classification_status,
            scam_types=scam_types,
            baseline=baseline,
        )
        # Read the pinned manifest on every call. No stale approval cache.
        manifest = load_approval_manifest(approval_path)
        candidates = resolve_approved_candidates(
            context=context, baseline=baseline, manifest=manifest,
        )
        approvals = {item.action_id: item for item in manifest.actions}
        limitations = LIMITATIONS + (APPROVAL_LIMITATION,)
        if baseline.status == "partial":
            limitations += ("Some classified scam types are not covered by this knowledge base.",)

        return DeterministicAtomicGuidance(
            status=baseline.status,
            reason=baseline.reason,
            jurisdiction=baseline.jurisdiction,
            routing_status=baseline.routing_status,
            recommendations=tuple(
                ApprovedAtomicRecommendation(
                    recommendation_id=candidate.action_id,
                    text=candidate.canonical_action,
                    source_id=candidate.source_id,
                    evidence_quote=candidate.evidence_quote,
                    action_binding_sha256=approvals[candidate.action_id].action_binding_sha256,
                )
                for candidate in candidates
            ),
            citations=tuple(sorted(baseline.citations, key=lambda citation: citation.source_id)),
            unmapped_scam_types=baseline.unmapped_scam_types,
            limitations=limitations,
            approval_manifest_sha256=canonical_sha256(manifest.model_dump(mode="json")),
            human_content_approval_verified=True,
        )
    except (AtomicApprovalError, ValueError, TypeError, KeyError):
        logger.warning("Deterministic atomic guidance validation failed.")
        return unavailable_atomic_guidance(baseline, reason="validation_failed")
    except Exception as exc:  # noqa: BLE001
        # Optional guidance failure must not invalidate the financial assessment.
        logger.warning(
            "Deterministic atomic guidance unavailable: error_type=%s",
            type(exc).__name__,
        )
        return unavailable_atomic_guidance(baseline, reason="retrieval_error")
