
import pytest
from pydantic import ValidationError

from backend.app.schemas.llm_evidence import LLMEvidence


def test_valid_text_evidence():
    result = LLMEvidence(
        evidence_id="E001",
        source="text",
        category="urgency",
        evidence="Urgency-related language",
    )

    assert result.source == "text"
    assert result.url_index is None


def test_valid_url_evidence():
    result = LLMEvidence(
        evidence_id="E002",
        source="url",
        category="url_shortener",
        evidence="Known URL shortening service",
        url_index=1,
    )

    assert result.source == "url"
    assert result.url_index == 1


@pytest.mark.parametrize(
    "evidence_id",
    ["E001", "E025", "E999", "E1000"],
)
def test_valid_evidence_ids(evidence_id):
    result = LLMEvidence(
        evidence_id=evidence_id,
        source="text",
        category="urgency",
        evidence="Urgency-related language",
    )

    assert result.evidence_id == evidence_id


@pytest.mark.parametrize(
    "evidence_id",
    ["", "E1", "001", "URL001", "e001", "E-001"],
)
def test_invalid_evidence_ids(evidence_id):
    with pytest.raises(ValidationError):
        LLMEvidence(
            evidence_id=evidence_id,
            source="text",
            category="urgency",
            evidence="Urgency-related language",
        )


def test_invalid_source():
    with pytest.raises(ValidationError):
        LLMEvidence(
            evidence_id="E001",
            source="unknown",
            category="urgency",
            evidence="Urgency-related language",
        )


def test_url_evidence_requires_url_index():
    with pytest.raises(
        ValidationError,
        match="URL evidence requires a URL index",
    ):
        LLMEvidence(
            evidence_id="E001",
            source="url",
            category="url_shortener",
            evidence="Known URL shortening service",
        )


def test_text_evidence_rejects_url_index():
    with pytest.raises(
        ValidationError,
        match="Text evidence must not have a URL index",
    ):
        LLMEvidence(
            evidence_id="E001",
            source="text",
            category="urgency",
            evidence="Urgency-related language",
            url_index=1,
        )


@pytest.mark.parametrize("url_index", [0, -1, -10])
def test_invalid_url_index(url_index):
    with pytest.raises(ValidationError):
        LLMEvidence(
            evidence_id="E001",
            source="url",
            category="url_shortener",
            evidence="Known URL shortening service",
            url_index=url_index,
        )


def test_empty_category():
    with pytest.raises(ValidationError):
        LLMEvidence(
            evidence_id="E001",
            source="text",
            category="",
            evidence="Urgency-related language",
        )


def test_empty_evidence():
    with pytest.raises(ValidationError):
        LLMEvidence(
            evidence_id="E001",
            source="text",
            category="urgency",
            evidence="",
        )


def test_evidence_serialization():
    result = LLMEvidence(
        evidence_id="E001",
        source="url",
        category="insecure_scheme",
        evidence="HTTP",
        url_index=2,
    )

    assert result.model_dump() == {
        "evidence_id": "E001",
        "source": "url",
        "category": "insecure_scheme",
        "evidence": "HTTP",
        "url_index": 2,
    }
