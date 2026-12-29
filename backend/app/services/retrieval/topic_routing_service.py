"""Pilot guidance routing using validated classification labels, not message text.

The existing classification taxonomy is unchanged. Only direct source matches
are authorized. No route is not a verdict that a message is safe.
"""
import argparse
import json
from dataclasses import dataclass
from typing import get_args

from backend.app.schemas.financial_classification import (
    Classification,
    FinancialClassification,
    ScamType,
)
from backend.app.services.retrieval.document_loader import (
    RegistryValidationError,
    require,
)
from backend.app.services.retrieval.retrieval_service import (
    SUPPORTED_JURISDICTION,
    LocalGuidanceRetriever,
    open_local_retriever,
    result_envelope,
)

REGISTRY_ID = "finsafe_sg_seed_v1"
ROUTED_TOP_K = 4

# Four directly applicable guidance summaries in the current pilot registry.
# Shared or generic topics alone cannot authorize additional source IDs.
TYPE_TO_TOPIC: dict[ScamType, str] = {
    "credential_theft": "phishing",
    "bank_impersonation": "phishing",
    "phishing": "phishing",
    "job_task_scam": "job_scam",
    "government_impersonation": "government_impersonation",
    "investment_scam": "investment_scam",
}
TOPIC_TO_SOURCE = {
    "phishing": "SG-001",
    "job_scam": "SG-002",
    "government_impersonation": "SG-004",
    "investment_scam": "SG-005",
}
TOPIC_QUERY = {
    "phishing": "Phishing and impersonation to obtain banking credentials",
    "job_scam": "Fraudulent recruitment and task jobs requiring advance payments",
    "government_impersonation": "Impersonation of public authorities demanding bank information or transfers",
    "investment_scam": "Unsolicited investment offers and misleading promises of returns",
}


@dataclass(frozen=True)
class GuidanceRoute:
    status: str
    jurisdiction: str
    topics: tuple[str, ...] = ()
    mapped_scam_types: tuple[str, ...] = ()
    unmapped_scam_types: tuple[str, ...] = ()

    @property
    def source_ids(self) -> tuple[str, ...]:
        return tuple(TOPIC_TO_SOURCE[topic] for topic in self.topics)

    @property
    def query(self) -> str:
        return ". ".join(TOPIC_QUERY[topic] for topic in self.topics)


def plan_guidance_route(
    *,
    jurisdiction: str | None,
    classification_status: str,
    classification: Classification,
    scam_types: tuple[ScamType, ...],
) -> GuidanceRoute:
    """Plan from trusted structured labels only; never accept free-text search."""
    if jurisdiction != SUPPORTED_JURISDICTION:
        return GuidanceRoute("unsupported_jurisdiction", jurisdiction or "Unknown")
    if classification_status != "completed":
        return GuidanceRoute("classification_unavailable", jurisdiction)

    require(classification in get_args(Classification), "Unknown classification.")
    require(
        isinstance(scam_types, tuple)
        and all(isinstance(label, str) and label in get_args(ScamType) for label in scam_types),
        "Invalid scam type labels.",
    )
    require(len(scam_types) == len(set(scam_types)), "Duplicate scam type.")
    require("unknown" not in scam_types or len(scam_types) == 1, "Conflicting scam types.")
    if classification == "potentially_legitimate":
        require(not scam_types, "Inconsistent potentially legitimate classification.")
        return GuidanceRoute("not_applicable", jurisdiction)
    if classification == "uncertain":
        return GuidanceRoute("uncertain_classification", jurisdiction)

    mapped = tuple(sorted(label for label in scam_types if label in TYPE_TO_TOPIC))
    unmapped = tuple(sorted(label for label in scam_types if label not in TYPE_TO_TOPIC))
    topics = tuple(sorted({TYPE_TO_TOPIC[label] for label in mapped}))
    if not topics:
        return GuidanceRoute(
            "no_supported_topic", jurisdiction, unmapped_scam_types=unmapped,
        )
    return GuidanceRoute(
        "partial_route" if unmapped else "routed", jurisdiction, topics, mapped, unmapped,
    )


def select_routed_points(retriever: LocalGuidanceRetriever, route: GuidanceRoute) -> list[dict]:
    """Bind routes to verified source IDs and topics, before ranking."""
    require(retriever.index.get("registry_id") == REGISTRY_ID, "Route registry mismatch.")
    require(bool(route.topics), "Cannot select points for an empty route.")
    selected = []
    for topic in route.topics:
        source_id = TOPIC_TO_SOURCE[topic]
        matching = [
            point for point in retriever.points.values()
            if point["payload"]["source_id"] == source_id
            and point["payload"]["jurisdiction"] == route.jurisdiction
            and point["payload"]["content_mode"] == "summary"
            and topic in point["payload"]["topics"]
        ]
        # Pilot deliberately has one chunk per guidance source. A changed
        # registry or chunking scheme needs a reviewed routing policy.
        require(len(matching) == 1, "Routed guidance is missing or has unexpected chunks.")
        selected.extend(matching)
    return selected


class ScopedGuidanceRetriever(LocalGuidanceRetriever):
    """Limit candidate retrieval within Qdrant and verify returned point IDs."""

    def __init__(self, base: LocalGuidanceRetriever, route: GuidanceRoute):
        super().__init__(base.client, base.encoder, base.index, select_routed_points(base, route))
        self.route = route

    def _query_points(self, vector, jurisdiction, limit, min_score):
        from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue

        response = self.client.query_points(
            collection_name=self.index["collection_name"],
            query=vector,
            query_filter=Filter(must=[
                FieldCondition(key="jurisdiction", match=MatchValue(value=jurisdiction)),
                FieldCondition(key="content_mode", match=MatchValue(value="summary")),
                FieldCondition(key="topics", match=MatchAny(any=list(self.route.topics))),
                FieldCondition(key="source_id", match=MatchAny(any=list(self.route.source_ids))),
            ]),
            limit=limit,
            score_threshold=min_score,
            with_payload=True,
            with_vectors=False,
        )
        return response.points


def execute_guidance_route(
    route: GuidanceRoute, retriever: LocalGuidanceRetriever | None = None,
) -> dict:
    """Return bounded candidates, or abstain without encoding or querying."""
    if not route.topics:
        result = result_envelope(route.jurisdiction, ROUTED_TOP_K, None, route.status, [])
    else:
        require(retriever is not None, "A verified retriever is required for a supported route.")
        scoped = ScopedGuidanceRetriever(retriever, route)
        result = scoped.retrieve(route.query, route.jurisdiction, top_k=ROUTED_TOP_K)
        # No silent missing candidates: all approved sources fit inside the
        # four-result ceiling and no score threshold is applied.
        require(
            {hit["source_id"] for hit in result["results"]} == set(route.source_ids),
            "Routed retrieval is incomplete.",
        )
    result.update({
        "routing_status": route.status,
        "routed_topics": list(route.topics),
        "mapped_scam_types": list(route.mapped_scam_types),
        "unmapped_scam_types": list(route.unmapped_scam_types),
        "authorized_source_ids": list(route.source_ids),
        "query_origin": "controlled_classification_labels",
        "relevance_requires_validation": True,
        "external_llm_called_by_service": False,
    })
    return result


def retrieve_for_assessment(
    *,
    assessment: FinancialClassification,
    classification_status: str,
    jurisdiction: str | None,
    retriever: LocalGuidanceRetriever | None = None,
) -> dict:
    """Future message-service adapter: receives the validated assessment only."""
    route = plan_guidance_route(
        jurisdiction=jurisdiction,
        classification_status=classification_status,
        classification=assessment.classification,
        scam_types=assessment.scam_types,
    )
    return execute_guidance_route(route, retriever)


# Scenario labels are manually supplied, NOT predicted by an LLM. This is a
# routing smoke test rather than an estimate of end-to-end classification accuracy.
SMOKE_CASES = (
    ("job", "Singapore", "completed", "likely_scam", ("job_task_scam",), "routed", ("SG-002",)),
    ("bank", "Singapore", "completed", "suspicious", ("bank_impersonation", "credential_theft"), "routed", ("SG-001",)),
    ("government", "Singapore", "completed", "likely_scam", ("government_impersonation",), "routed", ("SG-004",)),
    ("investment", "Singapore", "completed", "likely_scam", ("investment_scam",), "routed", ("SG-005",)),
    ("multiple", "Singapore", "completed", "likely_scam", ("job_task_scam", "phishing"), "routed", ("SG-001", "SG-002")),
    ("all_topics", "Singapore", "completed", "likely_scam", ("phishing", "job_task_scam", "government_impersonation", "investment_scam"), "routed", ("SG-001", "SG-002", "SG-004", "SG-005")),
    ("partial", "Singapore", "completed", "likely_scam", ("phishing", "delivery_parcel_scam"), "partial_route", ("SG-001",)),
    ("broad_payment", "Singapore", "completed", "suspicious", ("payment_fraud",), "no_supported_topic", ()),
    ("unknown", "Singapore", "completed", "suspicious", ("unknown",), "no_supported_topic", ()),
    ("legitimate", "Singapore", "completed", "potentially_legitimate", (), "not_applicable", ()),
    ("uncertain", "Singapore", "completed", "uncertain", ("phishing",), "uncertain_classification", ()),
    ("blocked", "Singapore", "blocked_injection", "uncertain", ("unknown",), "classification_unavailable", ()),
    ("disabled", "Singapore", "external_disabled", "uncertain", ("unknown",), "classification_unavailable", ()),
    ("nonlocal", "India", "completed", "likely_scam", ("job_task_scam",), "unsupported_jurisdiction", ()),
)


def run_smoke(retriever: LocalGuidanceRetriever) -> dict:
    cases = []
    for case_id, jurisdiction, status, classification, labels, route_status, expected in SMOKE_CASES:
        route = plan_guidance_route(
            jurisdiction=jurisdiction,
            classification_status=status,
            classification=classification,
            scam_types=labels,
        )
        result = execute_guidance_route(route, retriever)
        actual = sorted(item["source_id"] for item in result["results"])
        passed = route.status == route_status and actual == sorted(expected)
        cases.append({
            "case": case_id,
            "routing_status": route.status,
            "expected_source_ids": sorted(expected),
            "actual_source_ids": actual,
            "passed": passed,
            "unmapped_scam_types": result["unmapped_scam_types"],
        })
    passed_count = sum(case["passed"] for case in cases)
    return {
        "cases": cases,
        "total": len(cases),
        "passed": passed_count,
        "failed": len(cases) - passed_count,
        "evaluation_type": "synthetic classification-label routing contract",
        "live_classification_evaluated": False,
        "production_approved": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--jurisdiction", default=SUPPORTED_JURISDICTION)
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
                    result = execute_guidance_route(route, retriever)
            else:
                result = execute_guidance_route(route)
    except (OSError, ImportError, RegistryValidationError) as exc:
        parser.exit(1, f"Guidance routing failed: {exc}\n")

    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    if args.smoke_test and result["failed"]:
        parser.exit(1, "Routing smoke cases failed.\n")


if __name__ == "__main__":
    main()
