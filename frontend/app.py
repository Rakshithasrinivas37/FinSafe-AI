import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000/api/v1/analyse/message"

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
        "The AI provider is not configured."
    ),
    "provider_failure": (
        "The AI provider is temporarily unavailable."
    ),
    "invalid_response": (
        "The AI response did not pass validation."
    ),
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


st.set_page_config(
    page_title="FinSafe AI",
    page_icon="🛡️",
    layout="centered",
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
        "analysis remains available without consent."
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