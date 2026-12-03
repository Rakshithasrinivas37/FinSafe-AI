
import pytest

from backend.app.schemas.llm_evidence import LLMEvidence
from backend.app.schemas.llm_response import (
    EvidenceExplanation,
    LLMStructuredResponse,
)
from backend.app.schemas.risk import RiskAssessment
from backend.app.services.llm.evidence_validator import (
    EvidenceValidationError,
)
from backend.app.services.llm.explanation_renderer import (
    escape_markdown,
    render_structured_explanation,
)


@pytest.fixture
def evidence_items():
    return [
        LLMEvidence(
            evidence_id="E001",
            source="text",
            category="urgency",
            evidence="Language creating pressure",
        ),
        LLMEvidence(
            evidence_id="E002",
            source="url",
            category="url_shortener",
            evidence="Known URL shortening service",
            url_index=2,
        ),
    ]


@pytest.fixture
def response():
    return LLMStructuredResponse(
        summary="Potential warning signs were detected.",
        indicator_explanations=[
            EvidenceExplanation(
                evidence_id="E002",
                explanation="The destination is uncertain.",
            ),
            EvidenceExplanation(
                evidence_id="E001",
                explanation="Creates pressure to act.",
            ),
        ],
        recommended_actions=[
            "Verify the request independently.",
        ],
        limitations="Detection does not prove fraud.",
    )


@pytest.fixture
def risk_assessment():
    return RiskAssessment(
        risk_level="medium",
        reasons=["Potential warning signs"],
        explanation="The destination has not been verified.",
    )


def test_render_risk_level(
    response,
    evidence_items,
    risk_assessment,
):
    result = render_structured_explanation(
        response,
        evidence_items,
        risk_assessment,
    )

    assert "**Risk level:** Medium" in result


def test_render_trusted_evidence(
    response,
    evidence_items,
    risk_assessment,
):
    result = render_structured_explanation(
        response,
        evidence_items,
        risk_assessment,
    )

    assert "Language creating pressure" in result
    assert "Known URL shortening service" in result


def test_render_source_association(
    response,
    evidence_items,
    risk_assessment,
):
    result = render_structured_explanation(
        response,
        evidence_items,
        risk_assessment,
    )

    assert "**Source:** Message text" in result
    assert "**Source:** URL 2" in result


def test_preserve_original_evidence_order(
    response,
    evidence_items,
    risk_assessment,
):
    result = render_structured_explanation(
        response,
        evidence_items,
        risk_assessment,
    )

    assert result.index("### Urgency") < result.index(
        "### Url Shortener"
    )


def test_render_recommended_actions(
    response,
    evidence_items,
    risk_assessment,
):
    result = render_structured_explanation(
        response,
        evidence_items,
        risk_assessment,
    )

    assert "## Recommended actions" in result
    assert "Verify the request independently" in result


def test_preserve_deterministic_limitations(
    response,
    evidence_items,
    risk_assessment,
):
    result = render_structured_explanation(
        response,
        evidence_items,
        risk_assessment,
    )

    assert "The destination has not been verified" in result
    assert "Detection does not prove fraud" in result


def test_render_without_indicators(
    response,
    risk_assessment,
):
    response.indicator_explanations = []

    result = render_structured_explanation(
        response,
        [],
        risk_assessment,
    )

    assert "## Detected warning signs" not in result


def test_render_rejects_invalid_references(
    response,
    evidence_items,
    risk_assessment,
):
    response.indicator_explanations = []

    with pytest.raises(EvidenceValidationError):
        render_structured_explanation(
            response,
            evidence_items,
            risk_assessment,
        )


def test_escape_markdown():
    assert escape_markdown(
        "**Important**"
    ) == r"\*\*Important\*\*"


def test_escape_markdown_heading():
    assert escape_markdown(
        "# Fake heading"
    ) == r"\# Fake heading"


def test_normalize_whitespace():
    assert escape_markdown(
        "Verify\n\n independently"
    ) == "Verify independently"
