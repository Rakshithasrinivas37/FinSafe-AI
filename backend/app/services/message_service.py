import logging

from backend.app.schemas.message import (
    MessageAnalysisRequest,
    MessageAnalysisResponse,
)
from backend.app.services.indicator_service import (
    extract_financial_transaction_requests,
    extract_secrecy_indicators,
    extract_sensitive_information_requests,
    extract_threat_indicators,
    extract_urgency_indicators,
)
from backend.app.services.llm.evidence_preparation_service import (
    EvidencePreparationError,
    prepare_llm_evidence,
)
from backend.app.services.llm.llm_service import (
    LLMServiceError,
    generate_structured_explanation,
)
from backend.app.services.risk_assessment.combined_risk_assessor import (
    assess_combined_risk,
)
from backend.app.services.url_analysis.url_detection_service import (
    detect_message_urls,
)

logger = logging.getLogger(__name__)


def analyze_message(
    request: MessageAnalysisRequest,
) -> MessageAnalysisResponse:
    """Analyze text and URL properties in a message."""

    urgency_indicators = extract_urgency_indicators(
        request.message
    )

    threat_indicators = extract_threat_indicators(
        request.message
    )

    sensitive_information_indicators = (
        extract_sensitive_information_requests(
            request.message
        )
    )

    transaction_indicators = (
        extract_financial_transaction_requests(
            request.message
        )
    )

    secrecy_indicators = extract_secrecy_indicators(
        request.message
    )

    indicators = (
        urgency_indicators
        + threat_indicators
        + sensitive_information_indicators
        + transaction_indicators
        + secrecy_indicators
    )

    url_results = detect_message_urls(
        request.message
    )

    risk_assessment = assess_combined_risk(
        indicators,
        url_results,
    )

    analysis = risk_assessment.explanation

    try:
        evidence_items = prepare_llm_evidence(
            indicators,
            url_results,
        )

        analysis = generate_structured_explanation(
            evidence_items,
            risk_assessment,
            has_urls=bool(url_results),
        )

    except EvidencePreparationError:
        logger.warning(
            "Evidence preparation failed; "
            "using deterministic fallback."
        )

    except LLMServiceError as exc:
        logger.warning(
            "LLM explanation failed: %s. "
            "Using deterministic fallback.",
            str(exc),
        )

    return MessageAnalysisResponse(
        status="completed",
        message="Message analysis completed.",
        analysis=analysis,
        indicators=indicators,
        risk_assessment=risk_assessment,
        url_results=url_results,
    )
