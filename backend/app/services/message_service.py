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
from backend.app.services.retrieval.guidance_runtime import GuidanceRuntime
from backend.app.services.risk_assessment.combined_risk_assessor import (
    assess_combined_risk,
)
from backend.app.services.url_analysis.url_detection_service import (
    detect_message_urls,
)

logger = logging.getLogger(__name__)

CLASSIFICATION_PROMPT_ENV = "FINSAFE_CLASSIFICATION_PROMPT_VERSION"
DEFAULT_CLASSIFICATION_PROMPT = "v3_few_shot_reference"
LIVE_CLASSIFICATION_PROMPTS = frozenset({
    DEFAULT_CLASSIFICATION_PROMPT,
    "v4_multilabel_reference",
})


def resolve_classification_prompt_version() -> str | None:
    """Allow only evaluated runtime prompt versions; invalid config is disabled."""
    version = os.getenv(
        CLASSIFICATION_PROMPT_ENV, DEFAULT_CLASSIFICATION_PROMPT,
    ).strip()
    if version not in LIVE_CLASSIFICATION_PROMPTS:
        # Do not log arbitrary environment variable content.
        logger.warning("Invalid classification prompt configuration; external classification disabled.")
        return None
    return version


def analyze_message(
    request: MessageAnalysisRequest,
    *,
    detector: PromptInjectionDetector,
    guidance_runtime: GuidanceRuntime | None = None,
    groq_api_key: str | None = None,
    use_environment_key: bool = True,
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

    prompt_version = resolve_classification_prompt_version()
    if prompt_version is None:
        # Preserve local analysis and guardrail behaviour, but never send a
        # provider request or route guidance on an invalid configuration.
        external_enabled = False

    # Legacy direct callers retain their offline evaluation workflow. The HTTP
    # endpoint always explicitly disables environment credential fallback.
    provider_credentials = (
        {"groq_api_key": groq_api_key, "use_environment_key": use_environment_key}
        if groq_api_key is not None or not use_environment_key
        else {}
    )
    classification_run = classify_reference_message(
        message=request.message,
        detector=detector,
        allow_external=(
            external_enabled
            and request.external_processing_consent
        ),
        prompt_version=prompt_version or DEFAULT_CLASSIFICATION_PROMPT,
        enable_prompt_injection_detection=True,
        model=MODEL,
        external_processing_consent=(
            request.external_processing_consent
        ),
        **provider_credentials,
    )

    logger.info(
        "Financial classification: "
        "prompt_version=%s, status=%s, injection_status=%s, "
        "attempts=%d, latency_ms=%.2f",
        prompt_version or "invalid_configuration",
        classification_run.status,
        classification_run.injection_status,
        classification_run.attempts,
        classification_run.latency_ms,
    )

    financial_classification = (
        classification_run.assessment
    )

    # ======================================================
    # Optional source-grounded guidance (local, labels only)
    # ======================================================

    grounded_guidance = None
    if guidance_runtime is not None:
        guidance_status = (
            classification_run.status
            if external_enabled and request.external_processing_consent
            else "external_disabled"
        )
        grounded_guidance = guidance_runtime.guide(
            classification=financial_classification.classification,
            scam_types=financial_classification.scam_types,
            classification_status=guidance_status,
            injection_status=classification_run.injection_status,
            jurisdiction=request.jurisdiction,
        )
        if grounded_guidance is not None:
            logger.info(
                "Grounded guidance: status=%s, reason=%s, citations=%d",
                grounded_guidance.status,
                grounded_guidance.reason,
                len(grounded_guidance.citations),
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
        grounded_guidance=grounded_guidance,
    )
