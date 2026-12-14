import logging

from backend.app.guardrails.policy import evaluate_guardrail_policy
from backend.app.schemas.guardrail import GuardrailDecision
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
from backend.app.services.prompt_injection_service import (
    PromptInjectionDetector,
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
    """Analyze text and URL properties in a message."""

    try:
        detection_result = detector.detect(request.message)

        guardrail_decision = evaluate_guardrail_policy(
            detection_result
        )

        logger.info(
            "Prompt injection assessment: "
            "status=%s, reason=%s, "
            "token_count=%s, latency_ms=%.2f",
            detection_result.status,
            detection_result.reason,
            detection_result.token_count,
            detection_result.latency_ms,
        )

    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Input security assessment failed: %s",
            type(exc).__name__,
        )

        guardrail_decision = GuardrailDecision(
            prompt_injection_status="UNKNOWN",
            allow_external_llm=False,
            reason="prompt_injection_status_unknown",
        )

    logger.info(
        "Guardrail decision: status=%s, external_llm_allowed=%s",
        guardrail_decision.prompt_injection_status,
        guardrail_decision.allow_external_llm,
    )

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

    if guardrail_decision.allow_external_llm:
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

            logger.info(
                "LLM explanation generated successfully."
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
                type(exc).__name__,
            )

    else:
        logger.info(
            "External LLM execution blocked by guardrail policy: %s",
            guardrail_decision.reason,
        )

    return MessageAnalysisResponse(
        status="completed",
        message="Message analysis completed.",
        analysis=analysis,
        indicators=indicators,
        risk_assessment=risk_assessment,
        url_results=url_results,
    )
