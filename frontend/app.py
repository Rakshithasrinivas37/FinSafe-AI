import hashlib
import json
import os
import re

import requests
import streamlit as st

API_URL = os.getenv(
    "FINSAFE_API_URL",
    "http://127.0.0.1:8000/api/v1/analyse/message",
)

REQUEST_TIMEOUT = 150

CLASSIFICATION_LABELS = {
    "potentially_legitimate": "Potentially Legitimate",
    "suspicious": "Suspicious",
    "likely_scam": "Likely Scam",
    "uncertain": "Uncertain",
}

CLASSIFICATION_STATUS_MESSAGES = {
    "external_disabled": (
        "External AI processing is disabled or consent "
        "has not been provided."
    ),
    "blocked_injection": (
        "Semantic analysis was blocked by input "
        "security checks."
    ),
    "guardrail_failure": (
        "Input security checks could not be completed."
    ),
    "guardrail_required": (
        "Required input security checks were unavailable."
    ),
    "screening_failure": (
        "The message did not pass privacy screening."
    ),
    "approval_mismatch": (
        "External processing authorization failed."
    ),
    "missing_api_key": (
        "Enter your Groq API key in the sidebar to enable semantic analysis."
    ),
    "provider_failure": (
        "The AI provider request failed. Check your Groq API key, "
        "usage limits, or try again later."
    ),
    "invalid_response": (
        "The AI response did not pass validation."
    ),
}


# Pilot citation allowlist. Only these exact source/title/publisher/URL
# combinations can become clickable links. Update when the curated
# knowledge base and its reviewed action catalog are extended.
SCAMSHIELD_GUIDANCE_URL = (
    "https://www.scamshield.gov.sg/i-want-protection-from-scams/"
    "learn-to-recognise-scams/"
)
GUIDANCE_SOURCES = {
    "SG-001": (
        "Phishing Scams",
        "ScamShield",
        f"{SCAMSHIELD_GUIDANCE_URL}phishing-scams/",
    ),
    "SG-002": (
        "Job Scams",
        "ScamShield",
        f"{SCAMSHIELD_GUIDANCE_URL}job-scams/",
    ),
    "SG-004": (
        "Government Officials Impersonation Scams",
        "ScamShield",
        f"{SCAMSHIELD_GUIDANCE_URL}government-officials-impersonation-scams/",
    ),
    "SG-005": (
        "How to spot an investment scam",
        "MoneySense",
        "https://www.moneysense.gov.sg/how-to-spot-an-investment-scam/",
    ),
}

LEGACY_GUIDANCE_METHOD = "extractive_curated_actions"
ATOMIC_GUIDANCE_METHOD = "deterministic_approved_atomic_actions"
ATOMIC_CATALOG_VERSION = "atomic_action_catalog_v1"

GUIDANCE_UNAVAILABLE_MESSAGES = {
    "unsupported_jurisdiction": (
        "Source-backed guidance is currently available only for Singapore."
    ),
    "classification_unavailable": (
        "Source-backed guidance requires a completed semantic assessment."
    ),
    "uncertain_classification": (
        "The assessment is uncertain, so no topic-specific guidance was selected."
    ),
    "not_applicable": (
        "No topic-specific guidance was selected for this assessment. "
        "This does not establish that the message is safe."
    ),
    "no_supported_topic": (
        "The current knowledge base does not cover the identified scam type."
    ),
    "validation_failed": "The retrieved guidance could not be validated.",
    "retrieval_error": "The guidance service is temporarily unavailable.",
}


def format_label(value):
    return value.replace("_", " ").title()


def display_risk_level(risk_level):
    if risk_level == "high":
        st.error("🔴 HIGH RISK")

    elif risk_level == "medium":
        st.warning("🟠 MEDIUM RISK")

    elif risk_level == "low":
        st.info("🟢 LOW RISK")
        st.caption(
            "Low risk does not guarantee legitimacy."
        )

    else:
        st.warning("⚪ UNKNOWN RISK")


def display_semantic_assessment(result):
    st.subheader("Financial Safety Assessment")

    classification_status = result.get(
        "classification_status",
        "unknown",
    )

    assessment = result.get(
        "financial_classification",
        {},
    )

    if classification_status != "completed":
        st.warning(
            CLASSIFICATION_STATUS_MESSAGES.get(
                classification_status,
                "Semantic financial analysis is unavailable.",
            )
        )

        st.warning(
            "The overall financial safety assessment "
            "is incomplete."
        )

        display_risk_level("unknown")

        st.text(
            "Verify the request independently before "
            "taking any action."
        )

        return

    classification = assessment.get(
        "classification",
        "uncertain",
    )

    risk_level = assessment.get(
        "risk_level",
        "unknown",
    )

    classification_label = CLASSIFICATION_LABELS.get(
        classification,
        "Uncertain",
    )

    # Financial classification
    st.markdown("**Financial Classification**")

    if classification == "likely_scam":
        st.error(classification_label)

    elif classification == "suspicious":
        st.warning(classification_label)

    elif classification == "potentially_legitimate":
        st.info(classification_label)

    else:
        st.warning(classification_label)

    # Semantic risk assessment
    st.markdown("**Semantic Risk Level**")

    display_risk_level(risk_level)

    # Scam types
    scam_types = assessment.get("scam_types", [])

    if scam_types:
        st.markdown("**Potential Scam Types**")

        for scam_type in scam_types:
            st.text(format_label(scam_type))

    # AI-generated summary
    st.subheader("AI-Powered Analysis")

    summary = assessment.get("summary", "")

    if summary:
        st.text(summary)

    else:
        st.info("Analysis summary is unavailable.")

    # Semantic indicators
    st.subheader("Detected Financial Warning Signs")

    semantic_indicators = assessment.get(
        "indicators",
        [],
    )

    if semantic_indicators:
        for indicator in semantic_indicators:
            category = format_label(
                indicator.get("category", "unknown")
            )

            with st.container(border=True):
                st.text(category)

                st.markdown("**Supporting Evidence**")

                st.text(
                    indicator.get(
                        "evidence",
                        "Evidence unavailable.",
                    )
                )

                st.markdown("**Why this matters**")

                st.text(
                    indicator.get(
                        "explanation",
                        "Explanation unavailable.",
                    )
                )

    else:
        st.info(
            "No semantic warning signs were identified. "
            "This does not establish that the message "
            "is safe."
        )

    # Recommended actions
    st.subheader("Recommended Actions")

    st.caption(
        "AI-generated suggestions. Verify them through "
        "trusted official channels before acting."
    )

    recommended_actions = assessment.get(
        "recommended_actions",
        [],
    )

    if recommended_actions:
        for index, action in enumerate(
            recommended_actions,
            start=1,
        ):
            st.text(f"{index}. {action}")

    else:
        st.text(
            "Verify the request independently "
            "before acting."
        )

    # Limitations
    st.subheader("Assessment Limitations")

    limitations = assessment.get(
        "limitations",
        [],
    )

    if limitations:
        for limitation in limitations:
            st.text(f"• {limitation}")

    st.caption(
        "Supporting evidence is checked against the "
        "privacy-screened message. This does not "
        "independently verify the sender or establish "
        "that every AI interpretation is correct."
    )


def nonempty_text(value):
    return isinstance(value, str) and bool(value.strip())


def is_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def validate_atomic_action(recommendation, citation):
    """Check the V1 wire binding; approval authority remains on the backend."""
    action_id = recommendation["recommendation_id"]
    source_id = citation["source_id"]
    quote = recommendation.get("evidence_quote")
    if (
        re.fullmatch(re.escape(source_id) + r"-A[0-9]{2}", action_id) is None
        or not nonempty_text(quote)
        or quote not in citation["summary"]
        or not is_sha256(recommendation.get("action_binding_sha256"))
    ):
        return False

    binding = {
        "catalog_version": ATOMIC_CATALOG_VERSION,
        "action_id": action_id,
        "source_id": source_id,
        "source_sha256": citation["text_sha256"],
        "canonical_action": recommendation["text"],
        "evidence_quote": quote,
    }
    encoded = json.dumps(
        binding, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest() == recommendation["action_binding_sha256"]


def validate_guidance_for_display(guidance):
    """Check citation links and relationships before rendering any advice."""
    if not isinstance(guidance, dict):
        return False

    method = guidance.get("generation_method", LEGACY_GUIDANCE_METHOD)
    if method not in (LEGACY_GUIDANCE_METHOD, ATOMIC_GUIDANCE_METHOD):
        return False
    atomic = method == ATOMIC_GUIDANCE_METHOD
    if atomic:
        if (
            guidance.get("human_content_approval_verified") is not True
            or not is_sha256(guidance.get("approval_manifest_sha256"))
            or guidance.get("production_approved") is not False
            or guidance.get("live_source_verification_performed") is not False
            or guidance.get("external_llm_called_by_service") is not False
        ):
            return False
    elif (
        guidance.get("human_content_approval_verified") is not None
        or guidance.get("approval_manifest_sha256") is not None
    ):
        # Do not silently interpret a damaged atomic response as legacy advice.
        return False

    if guidance.get("jurisdiction") != "Singapore":
        return False

    status = guidance.get("status")
    if status not in ("available", "partial"):
        return False

    expected_reason = (
        "matched_topics" if status == "available" else "partial_route"
    )
    if guidance.get("reason") != expected_reason:
        return False

    unmapped = guidance.get("unmapped_scam_types")
    if not isinstance(unmapped, list) or not all(
        nonempty_text(item) for item in unmapped
    ):
        return False
    if bool(unmapped) != (status == "partial"):
        return False

    recommendations = guidance.get("recommendations")
    citations = guidance.get("citations")

    if not isinstance(recommendations, list) or not recommendations:
        return False
    if not isinstance(citations, list) or not citations:
        return False

    sources = {}
    for citation in citations:
        if not isinstance(citation, dict):
            return False

        source_id = citation.get("source_id")
        if (
            not isinstance(source_id, str)
            or source_id not in GUIDANCE_SOURCES
            or source_id in sources
        ):
            return False

        metadata = (
            citation.get("title"),
            citation.get("publisher"),
            citation.get("url"),
        )
        if metadata != GUIDANCE_SOURCES[source_id]:
            return False

        if (
            citation.get("jurisdiction") != "Singapore"
            or citation.get("content_kind") != "curated_paraphrase"
            or not nonempty_text(citation.get("summary"))
            or not nonempty_text(citation.get("reviewed_on"))
        ):
            return False

        if atomic:
            digest = hashlib.sha256(citation["summary"].encode("utf-8")).hexdigest()
            if citation.get("text_sha256") != digest:
                return False

        sources[source_id] = citation

    used_sources = set()
    recommendation_ids = set()
    for recommendation in recommendations:
        if not isinstance(recommendation, dict):
            return False

        source_id = recommendation.get("source_id")
        recommendation_id = recommendation.get("recommendation_id")
        action = recommendation.get("text")

        if (
            not isinstance(source_id, str)
            or source_id not in sources
            or not nonempty_text(recommendation_id)
            or recommendation_id in recommendation_ids
            or not nonempty_text(action)
        ):
            return False

        if atomic:
            if not validate_atomic_action(recommendation, sources[source_id]):
                return False
        elif (
            action not in sources[source_id]["summary"]
            or "evidence_quote" in recommendation
            or "action_binding_sha256" in recommendation
        ):
            return False

        recommendation_ids.add(recommendation_id)
        used_sources.add(source_id)

    return used_sources == set(sources)


def display_grounded_guidance(result, jurisdiction):
    """Display optional local knowledge-base advice separately from the LLM."""
    guidance = result.get("grounded_guidance")

    # Older backends and disabled guidance return no guidance object.
    if guidance is None:
        return

    st.subheader("Source-Backed Safety Guidance")

    if not isinstance(guidance, dict):
        st.warning("Source-backed guidance could not be validated.")
        return

    if guidance.get("status") == "unavailable":
        reason = guidance.get("reason")
        st.info(
            GUIDANCE_UNAVAILABLE_MESSAGES.get(
                reason if isinstance(reason, str) else "",
                "No source-backed guidance is available for this result.",
            )
        )
        return

    assessment = result.get("financial_classification")
    if (
        jurisdiction != "Singapore"
        or result.get("classification_status") != "completed"
        or not isinstance(assessment, dict)
        or assessment.get("classification") not in ("likely_scam", "suspicious")
        or not validate_guidance_for_display(guidance)
    ):
        st.warning("Source-backed guidance could not be validated.")
        return

    st.caption(
        "These actions come from FinSafe AI's curated Singapore "
        "knowledge base, not from the AI-generated assessment. "
        "They do not verify the sender or establish that the "
        "message is fraudulent."
    )

    atomic = guidance.get("generation_method") == ATOMIC_GUIDANCE_METHOD
    if atomic:
        st.caption(
            "Human-reviewed catalog actions (approval verified by the backend). "
            "Content review does not verify this assessment or approve "
            "the application for production use."
        )

    if guidance["status"] == "partial":
        st.warning(
            "Only some identified scam types are covered by the "
            "current knowledge base."
        )
        st.text(
            "Not covered: "
            + ", ".join(
                format_label(item) for item in guidance["unmapped_scam_types"]
            )
        )

    st.markdown("**Recommended Safety Actions**")

    sources = {citation["source_id"]: citation for citation in guidance["citations"]}
    for index, recommendation in enumerate(
        guidance["recommendations"], start=1
    ):
        if atomic:
            citation = sources[recommendation["source_id"]]
            with st.container(border=True):
                st.text(f"{index}. {recommendation['text']}")
                st.text(f"Source: {citation['title']} — {citation['publisher']}")
                with st.expander(f"View supporting evidence (action {index})"):
                    st.caption(
                        "Excerpt from a curated paraphrase, not an official quotation."
                    )
                    st.text(recommendation["evidence_quote"])
                st.link_button(
                    f"Open official source for action {index}", citation["url"]
                )
        else:
            st.text(f"{index}. {recommendation['text']}")
            st.caption(f"Source: {recommendation['source_id']}")

    st.subheader("Supporting Official Sources")
    st.caption(
        "Open the official pages to check the guidance independently. "
        "The summaries below are curated paraphrases, not official "
        "quotations. Live pages have not been rechecked by the service."
    )

    for citation in guidance["citations"]:
        with st.container(border=True):
            st.text(f"{citation['source_id']} — {citation['title']}")
            st.text(
                f"{citation['publisher']} | "
                f"Reviewed: {citation['reviewed_on']}"
            )

            with st.expander("View curated source summary"):
                st.text(citation["summary"])

            if not atomic:
                st.link_button(
                    f"Open {citation['title']} (official site)",
                    citation["url"],
                )


def display_rule_based_assessment(result):
    risk_assessment = result.get(
        "risk_assessment",
        {},
    )

    risk_level = risk_assessment.get(
        "risk_level",
        "unknown",
    )

    indicators = result.get(
        "indicators",
        [],
    )

    with st.expander(
        "Supplementary Rule-Based Findings",
        expanded=risk_level in ("medium", "high"),
    ):
        st.caption(
            "These findings are generated by local "
            "text and URL detection rules. They are "
            "not the overall financial safety verdict."
        )

        st.markdown("**Rule-Based Risk Level**")

        display_risk_level(risk_level)

        st.markdown("**Rule-Based Explanation**")

        st.text(
            risk_assessment.get(
                "explanation",
                "No risk explanation available.",
            )
        )

        st.markdown("**Detected Rule-Based Indicators**")

        if indicators:
            for indicator in indicators:
                category = format_label(
                    indicator.get(
                        "category",
                        "unknown",
                    )
                )

                matched_text = indicator.get(
                    "matched_text",
                    "",
                )

                with st.container(border=True):
                    st.text(category)
                    st.text(matched_text)

        else:
            st.info(
                "No known rule-based warning signs "
                "were detected."
            )

        st.markdown("**Risk Assessment Reasons**")

        reasons = risk_assessment.get(
            "reasons",
            [],
        )

        if reasons:
            for reason in reasons:
                st.text(f"• {reason}")

        else:
            st.text("No specific reasons available.")


def display_assessment_disagreement(result):
    assessment = result.get(
        "financial_classification",
        {},
    )

    semantic_risk = assessment.get(
        "risk_level",
        "unknown",
    )

    local_risk = result.get(
        "risk_assessment",
        {},
    ).get(
        "risk_level",
        "unknown",
    )

    if result.get("classification_status") != "completed":
        if local_risk in ("medium", "high"):
            st.warning(
                "Local analysis detected financial warning signs. "
                "Semantic analysis was not completed. "
                "Treat the message cautiously and verify it independently."
            )
        return

    if (
        local_risk in ("medium", "high")
        and semantic_risk in ("low", "unknown")
    ):
        st.warning(
            "Local analysis identified financial warning "
            "signs that are not reflected in the semantic "
            "risk level. Treat the message cautiously "
            "and verify it independently."
        )

    elif (
        semantic_risk in ("medium", "high")
        and local_risk == "low"
    ):
        st.info(
            "Semantic analysis identified potential risks "
            "that were not captured by the local rules."
        )

    elif (
        local_risk == "high"
        and semantic_risk == "medium"
    ):
        st.warning(
            "Local analysis identified higher risk than "
            "semantic analysis. Do not disregard the "
            "local warning signs."
        )


def clear_groq_api_key():
    st.session_state["finsafe_groq_api_key"] = ""


st.set_page_config(
    page_title="FinSafe AI",
    page_icon="🛡️",
    layout="centered",
)

st.sidebar.header("Configurations")
raw_key = st.sidebar.text_input(
    "Groq API Key",
    type="password",
    key="finsafe_groq_api_key",
    max_chars=512,
    placeholder="Enter your Groq API key",
)
groq_api_key = raw_key.strip() if isinstance(raw_key, str) else ""
if groq_api_key:
    st.sidebar.success("API key entered (not yet verified)")
else:
    st.sidebar.info("No API key configured. Local analysis is available.")
st.sidebar.button(
    "Clear API key",
    on_click=clear_groq_api_key,
    disabled=not bool(groq_api_key),
)
st.sidebar.markdown("[Get a Groq API key](https://console.groq.com/keys)")
st.sidebar.caption(
    "Your key is held in the current session, not saved to disk. "
    "It is used only when you consent to external AI processing."
)

st.title("🛡️ FinSafe AI")

st.subheader(
    "Your Personal Financial Safety Assistant"
)

st.write(
    "Analyse suspicious messages and understand "
    "potential financial-safety risks."
)

st.info(
    "Prototype: Do not enter real OTPs, passwords, "
    "PINs, card numbers, banking credentials or other "
    "confidential personal information. Privacy "
    "screening reduces exposure but does not guarantee "
    "complete anonymization."
)

with st.form("message_analysis_form"):
    message = st.text_area(
        "Enter the message you want to analyse",
        placeholder=(
            "Example: Your bank account will be blocked. "
            "Verify your account immediately."
        ),
        height=180,
        max_chars=2000,
    )

    jurisdiction = st.selectbox(
        "Select your jurisdiction",
        ["Singapore", "India", "Indonesia", "Other"],
    )

    st.markdown("**External AI Processing**")

    st.caption(
        "Semantic analysis uses GPT-OSS-120B through "
        "Groq. If you consent, privacy-screened message "
        "content and supporting evidence may be sent "
        "to this external provider. Local rule-based "
        "analysis remains available without consent or an API key."
    )

    external_processing_consent = st.checkbox(
        "I consent to external AI processing of "
        "privacy-screened message content.",
        value=False,
    )

    submitted = st.form_submit_button(
        "Analyse Message",
        type="primary",
    )


if submitted:
    if not message.strip():
        st.warning("Please enter a message.")

    else:
        try:
            with st.spinner(
                "Analysing your message..."
            ):
                provider_credentials = {}
                if external_processing_consent and groq_api_key:
                    provider_credentials = {
                        "headers": {"Authorization": f"Bearer {groq_api_key}"},
                        "allow_redirects": False,
                    }
                response = requests.post(
                    API_URL,
                    json={
                        "message": message,
                        "jurisdiction": jurisdiction,
                        "external_processing_consent": (
                            external_processing_consent
                        ),
                    },
                    timeout=REQUEST_TIMEOUT,
                    **provider_credentials,
                )

            if response.status_code == 200:
                result = response.json()

                if not isinstance(result, dict):
                    raise ValueError(
                        "Invalid response structure."
                    )

                st.divider()

                st.header("Analysis Result")

                status = result.get(
                    "status",
                    "unknown",
                )

                if status == "completed":
                    st.success(
                        "Analysis completed successfully."
                    )

                else:
                    st.warning(
                        "Analysis is partially completed."
                    )

                display_assessment_disagreement(result)

                display_semantic_assessment(result)

                st.divider()

                display_grounded_guidance(result, jurisdiction)

                display_rule_based_assessment(result)

                st.divider()

                st.caption(
                    "Important: This is an automated "
                    "preliminary assessment, not a "
                    "definitive fraud verdict. A low-risk "
                    "result does not guarantee legitimacy. "
                    "Verify requests independently through "
                    "trusted official channels."
                )

            else:
                st.error(
                    f"API error: {response.status_code}"
                )

        except requests.exceptions.ConnectionError:
            st.error(
                "Unable to connect to the backend. "
                "Please start the FastAPI server."
            )

        except requests.exceptions.Timeout:
            st.error(
                "The backend request timed out. "
                "Please try again later."
            )

        except requests.exceptions.RequestException:
            st.error(
                "An unexpected network error occurred."
            )

        except ValueError:
            st.error(
                "The backend returned an invalid response."
            )