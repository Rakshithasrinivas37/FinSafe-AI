"""Extract reviewed action sentences from verified routed knowledge.

No user message, evidence quotation, classification explanation or generated
URL is used. Source summaries are FinSafe AI's curated paraphrases, not
verbatim official government publications.
"""
import argparse
import hashlib
import json
import logging
import math
from typing import get_args

from backend.app.schemas.financial_classification import (
    Classification,
    FinancialClassification,
    ScamType,
)
from backend.app.schemas.grounded_guidance import (
    GroundedGuidance,
    GuidanceCitation,
    GuidanceRecommendation,
)
from backend.app.services.retrieval.document_loader import (
    RegistryValidationError,
    parse_review_date,
    require,
    validate_url,
)
from backend.app.services.retrieval.retrieval_service import (
    LocalGuidanceRetriever,
    open_local_retriever,
)
from backend.app.services.retrieval.topic_routing_service import (
    SMOKE_CASES,
    GuidanceRoute,
    execute_guidance_route,
    plan_guidance_route,
    select_routed_points,
)

logger = logging.getLogger(__name__)

# Locally reviewed action sentences and the exact curated chunk text digests.
# Any change to a summary must trigger action-catalog review, not silent reuse.
ACTION_CATALOG = {
    "SG-001": (
        "628079063930cf7119e35a24134509a982dee69868eaf45f1116b66b39de44d0",
        (
            "Avoid opening unsolicited links or sharing authentication secrets.",
            "Check the request using contact details obtained independently from the organisation.",
        ),
    ),
    "SG-002": (
        "b8ab46ac46d3af533d9e55e66a708688d0f07c881139efdbb3e0cc5cb832aaf3",
        ("Verify the employer independently and avoid transferring money to obtain a job or unlock earnings.",),
    ),
    "SG-004": (
        "7243592c7a9279fba8c24e14580606036c9f486ac00c69569bad6d702a5ea805",
        ("Verify the identity by contacting the relevant agency independently.",),
    ),
    "SG-005": (
        "165de2d00f126b7a97fb74f748863e516b5db607f2189e5f4bbd03343d57a35d",
        ("Check regulatory status using MAS resources and independently confirm the identity of the firm and its representative.",),
    ),
}

NO_ROUTE_REASONS = {
    "unsupported_jurisdiction",
    "classification_unavailable",
    "uncertain_classification",
    "not_applicable",
    "no_supported_topic",
}
HIT_FIELDS = {
    "source_id", "chunk_id", "title", "publisher", "url", "topics", "jurisdiction", "text",
}
LIMITATIONS = (
    "This guidance is preliminary and does not establish whether the message is fraudulent or safe.",
    "Guidance relevance depends on the accuracy of the financial classification and knowledge-base coverage.",
    "The source summaries are curated paraphrases, not official quotations. Live pages have not been rechecked by this service.",
)


def unavailable_guidance(route: GuidanceRoute, reason: str) -> GroundedGuidance:
    return GroundedGuidance(
        status="unavailable",
        reason=reason,
        jurisdiction=route.jurisdiction,
        routing_status=route.status,
        unmapped_scam_types=route.unmapped_scam_types,
        limitations=LIMITATIONS + ("No source-grounded guidance is available for this result.",),
    )


def validate_retrieval_envelope(route: GuidanceRoute, result: dict) -> list[dict]:
    """Reject inconsistent routing metadata or fabricated candidate sets."""
    require(isinstance(result, dict), "Invalid retrieval result.")
    expected = {
        "jurisdiction": route.jurisdiction,
        "routing_status": route.status,
        "routed_topics": list(route.topics),
        "mapped_scam_types": list(route.mapped_scam_types),
        "unmapped_scam_types": list(route.unmapped_scam_types),
        "authorized_source_ids": list(route.source_ids),
        "query_origin": "controlled_classification_labels",
    }
    require(
        all(result.get(key) == value for key, value in expected.items()),
        "Retrieval routing metadata mismatch.",
    )
    hits = result.get("results")
    require(isinstance(hits, list), "Invalid retrieval candidates.")
    require(
        type(result.get("retrieval_count")) is int and result["retrieval_count"] == len(hits),
        "Retrieval count mismatch.",
    )
    expected_status = "ranked_candidates" if route.topics else route.status
    require(result.get("status") == expected_status, "Unexpected retrieval status.")

    if not route.topics:
        require(route.status in NO_ROUTE_REASONS and not hits, "Unexpected candidates for abstained route.")
        return []
    require(route.status in {"routed", "partial_route"}, "Invalid routed status.")
    require(len(hits) == len(route.source_ids), "Missing or excess routed sources.")
    seen = set()
    for hit in hits:
        require(isinstance(hit, dict) and set(hit) == HIT_FIELDS | {"score"}, "Invalid candidate fields.")
        source_id = hit["source_id"]
        require(
            isinstance(source_id, str) and source_id in route.source_ids and source_id not in seen,
            "Unknown, duplicate or unauthorized citation source.",
        )
        score = hit["score"]
        require(
            isinstance(score, (int, float)) and not isinstance(score, bool)
            and math.isfinite(score) and -1.000001 <= score <= 1.000001,
            "Invalid retrieval score.",
        )
        seen.add(source_id)
    require(seen == set(route.source_ids), "Routed source set mismatch.")
    return hits


def verify_candidate(hit: dict, payload: dict) -> None:
    require(
        all(hit[key] == payload.get(key) for key in HIT_FIELDS),
        "Retrieved citation metadata or summary differs from verified source.",
    )
    require(payload["content_mode"] == "summary", "Link-only reference cannot support guidance.")
    validate_url(payload["url"], payload["publisher"])
    parse_review_date(payload["reviewed_on"])


def extract_approved_actions(payload: dict) -> tuple[str, ...]:
    source = payload["source_id"]
    require(source in ACTION_CATALOG, "Source has no reviewed action mapping.")
    digest, actions = ACTION_CATALOG[source]
    summary = payload["text"]
    computed = hashlib.sha256(summary.encode("utf-8")).hexdigest()
    require(
        computed == digest == payload["text_sha256"],
        "Reviewed source text changed; action mapping must be reviewed.",
    )
    for action in actions:
        require(action in summary, "Reviewed action is absent from source text.")
    return actions


def build_grounded_guidance(
    route: GuidanceRoute,
    retrieval: dict,
    retriever: LocalGuidanceRetriever | None = None,
) -> GroundedGuidance:
    """Validate all evidence before building an all-or-nothing guidance response."""
    hits = validate_retrieval_envelope(route, retrieval)
    if not route.topics:
        return unavailable_guidance(route, route.status)
    require(retriever is not None, "Verified source index is required.")
    points = select_routed_points(retriever, route)
    verified = {point["payload"]["source_id"]: point["payload"] for point in points}
    recommendations = []
    citations = []
    for hit in hits:
        source_id = hit["source_id"]
        payload = verified[source_id]
        verify_candidate(hit, payload)
        actions = extract_approved_actions(payload)
        # Build from trusted verified payload, never the returned hit.
        for number, action in enumerate(actions, 1):
            recommendations.append(GuidanceRecommendation(
                recommendation_id=f"{source_id}-action-{number:02d}",
                text=action,
                source_id=source_id,
            ))
        citations.append(GuidanceCitation(
            source_id=source_id,
            chunk_id=payload["chunk_id"],
            title=payload["title"],
            publisher=payload["publisher"],
            url=payload["url"],
            jurisdiction=payload["jurisdiction"],
            reviewed_on=payload["reviewed_on"],
            summary=payload["text"],
            text_sha256=payload["text_sha256"],
        ))

    partial = route.status == "partial_route"
    return GroundedGuidance(
        status="partial" if partial else "available",
        reason="partial_route" if partial else "matched_topics",
        jurisdiction=route.jurisdiction,
        routing_status=route.status,
        recommendations=tuple(recommendations),
        citations=tuple(citations),
        unmapped_scam_types=route.unmapped_scam_types,
        limitations=LIMITATIONS + (
            ("Some classified scam types are not covered by this knowledge base.",)
            if partial else ()
        ),
    )


def generate_guidance(
    route: GuidanceRoute, retriever: LocalGuidanceRetriever | None = None,
) -> GroundedGuidance:
    """Failure boundary: guidance must not invalidate the main financial assessment."""
    try:
        retrieval = execute_guidance_route(route, retriever)
        return build_grounded_guidance(route, retrieval, retriever)
    except RegistryValidationError:
        logger.warning("Grounded guidance validation failed.")
        return unavailable_guidance(route, "validation_failed")
    except Exception as exc:  # noqa: BLE001
        # Intentional failure boundary for optional guidance.
        # Never log potentially sensitive exception contents.
        logger.warning(
            "Grounded guidance unavailable: error_type=%s",
            type(exc).__name__,
        )
        return unavailable_guidance(route, "retrieval_error")


def guidance_for_assessment(
    *,
    assessment: FinancialClassification,
    classification_status: str,
    jurisdiction: str | None,
    retriever: LocalGuidanceRetriever | None = None,
) -> GroundedGuidance:
    """Future application adapter; only validated classification labels are used."""
    route = plan_guidance_route(
        jurisdiction=jurisdiction,
        classification_status=classification_status,
        classification=assessment.classification,
        scam_types=assessment.scam_types,
    )
    return generate_guidance(route, retriever)


def run_smoke(retriever: LocalGuidanceRetriever) -> dict:
    cases = []
    for case_id, jurisdiction, status, classification, labels, route_status, expected in SMOKE_CASES:
        route = plan_guidance_route(
            jurisdiction=jurisdiction,
            classification_status=status,
            classification=classification,
            scam_types=labels,
        )
        result = generate_guidance(route, retriever)
        actual = sorted(citation.source_id for citation in result.citations)
        expected_status = (
            "partial" if route_status == "partial_route"
            else "available" if expected else "unavailable"
        )
        expected_reason = "matched_topics" if route_status == "routed" else route_status
        expected_action_count = sum(len(ACTION_CATALOG[source][1]) for source in expected)
        passed = (
            result.status == expected_status and result.reason == expected_reason
            and actual == sorted(expected)
            and len(result.recommendations) == expected_action_count
        )
        cases.append({
            "case": case_id,
            "status": result.status,
            "reason": result.reason,
            "recommendations": len(result.recommendations),
            "citation_source_ids": actual,
            "expected_citation_source_ids": sorted(expected),
            "passed": passed,
        })
    count = sum(case["passed"] for case in cases)
    return {
        "cases": cases,
        "total": len(cases),
        "passed": count,
        "failed": len(cases) - count,
        "evaluation_type": "synthetic classification labels and extractive grounding contract",
        "live_classification_evaluated": False,
        "external_llm_called_by_service": False,
        "production_approved": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--jurisdiction", default="Singapore")
    parser.add_argument("--classification-status", default="completed")
    parser.add_argument("--classification", choices=get_args(Classification))
    parser.add_argument("--scam-type", choices=get_args(ScamType), action="append", default=[])
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    try:
        require(args.threads > 0, "Thread count must be positive.")
        if args.smoke_test:
            require(args.classification is None and not args.scam_type, "Choose smoke test or individual labels.")
            with open_local_retriever(threads=args.threads) as retriever:
                result = run_smoke(retriever)
        else:
            require(args.classification is not None, "Provide --classification or --smoke-test.")
            route = plan_guidance_route(
                jurisdiction=args.jurisdiction,
                classification_status=args.classification_status,
                classification=args.classification,
                scam_types=tuple(args.scam_type),
            )
            if route.topics:
                with open_local_retriever(threads=args.threads) as retriever:
                    guidance = generate_guidance(route, retriever)
            else:
                guidance = generate_guidance(route)
            result = guidance.model_dump(mode="json")
    except (OSError, ImportError, RegistryValidationError) as exc:
        parser.exit(1, f"Guidance verification failed: {exc}\n")

    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    if args.smoke_test and result["failed"]:
        parser.exit(1, "Grounded guidance smoke cases failed.\n")


if __name__ == "__main__":
    main()
