import logging
import os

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
from backend.app.services.prompt_injection_service import (
    PromptInjectionDetector,
)
from backend.app.services.reference_classification_service import (
    MODEL,
    classify_reference_message,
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
    *,
    detector: PromptInjectionDetector,
) -> MessageAnalysisResponse:
    """Analyze financial safety using local and semantic analysis."""

    # ======================================================
    # Deterministic indicator detection
    # ======================================================

    indicators = (
        extract_urgency_indicators(request.message)
        + extract_threat_indicators(request.message)
        + extract_sensitive_information_requests(
            request.message
        )
        + extract_financial_transaction_requests(
            request.message
        )
        + extract_secrecy_indicators(request.message)
    )

    # ======================================================
    # URL analysis
    # ======================================================

    url_results = detect_message_urls(
        request.message
    )

    risk_assessment = assess_combined_risk(
        indicators,
        url_results,
    )

    # ======================================================
    # Semantic financial classification
    # ======================================================

    external_enabled = (
        os.getenv(
            "FINSAFE_SEMANTIC_CLASSIFICATION_ENABLED",
            "false",
        ).strip().lower()
        == "true"
    )

    classification_run = classify_reference_message(
        message=request.message,
        detector=detector,
        allow_external=(
            external_enabled
            and request.external_processing_consent
        ),
        prompt_version="v3_few_shot_reference",
        enable_prompt_injection_detection=True,
        model=MODEL,
        external_processing_consent=(
            request.external_processing_consent
        ),
    )

    logger.info(
        "Financial classification: "
        "status=%s, injection_status=%s, "
        "attempts=%d, latency_ms=%.2f",
        classification_run.status,
        classification_run.injection_status,
        classification_run.attempts,
        classification_run.latency_ms,
    )

    financial_classification = (
        classification_run.assessment
    )

    # ======================================================
    # Analysis response
    # ======================================================

    if classification_run.status == "completed":
        analysis = financial_classification.summary
        status = "completed"
        message = "Message analysis completed."

    else:
        analysis = (
            "Semantic financial analysis was unavailable. "
            "Local warning-sign analysis was completed. "
            "The absence of detected warning signs does "
            "not establish that a message is safe."
        )

        status = "partial"
        message = "Message analysis partially completed."

    return MessageAnalysisResponse(
        status=status,
        message=message,
        analysis=analysis,
        indicators=indicators,
        risk_assessment=risk_assessment,
        url_results=url_results,
        classification_status=classification_run.status,
        financial_classification=financial_classification,
    )