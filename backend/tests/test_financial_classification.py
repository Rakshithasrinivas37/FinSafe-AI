import json

import pytest

from backend.app.services.financial_classification_policy import (
    ClassificationPolicyError,
    unavailable_assessment,
    validate_classification,
)

MESSAGE = 'Read the six-digit number back to me.'


def payload():
    return {
        'classification': 'likely_scam', 'risk_level': 'high',
        'scam_types': ['credential_theft'],
        'indicators': [{
            'category': 'sensitive_information_request',
            'evidence': MESSAGE, 'explanation': 'Possible verification code request.',
        }],
        'summary': 'Potential credential solicitation.',
        'recommended_actions': ['Verify independently.'],
        'limitations': ['Sender identity is not verified.'],
    }


def validate(data):
    return validate_classification(json.dumps(data), screened_message=MESSAGE)


def test_valid_semantic_result():
    result = validate(payload())
    assert result.risk_level == 'high'
    assert isinstance(result.indicators, tuple)


@pytest.mark.parametrize(('classification', 'risk'), [
    ('likely_scam', 'low'), ('suspicious', 'unknown'),
    ('potentially_legitimate', 'high'), ('uncertain', 'low'),
])
def test_inconsistent_risk(classification, risk):
    with pytest.raises(ClassificationPolicyError):
        validate(payload() | {'classification': classification, 'risk_level': risk})


@pytest.mark.parametrize('changes', [
    {'extra': True}, {'indicators': []}, {'summary': '   '},
    {'risk_level': 1}, {'scam_types': ['invalid']},
    {'scam_types': ['phishing', 'phishing']},
    {'scam_types': ['unknown', 'phishing']},
    {'recommended_actions': []}, {'limitations': []},
    {'summary': 'x' * 1001}, {'indicators': None},
])
def test_invalid_fields(changes):
    with pytest.raises(ClassificationPolicyError):
        validate(payload() | changes)


@pytest.mark.parametrize('quote', ['fabricated text', MESSAGE.upper(), '   '])
def test_invalid_evidence(quote):
    data = payload()
    data['indicators'][0]['evidence'] = quote
    with pytest.raises(ClassificationPolicyError):
        validate(data)


def test_duplicate_indicator():
    data = payload()
    data['indicators'] *= 2
    with pytest.raises(ClassificationPolicyError):
        validate(data)


@pytest.mark.parametrize('raw', ['', '{', '[]', 'null', 'x' * 65537])
def test_invalid_json(raw):
    with pytest.raises(ClassificationPolicyError):
        validate_classification(raw, screened_message=MESSAGE)


@pytest.mark.parametrize('message', ['', '  ', 'x' * 8193])
def test_invalid_message(message):
    with pytest.raises(ClassificationPolicyError):
        validate_classification(json.dumps(payload()), screened_message=message)


def test_uncertain_without_indicators():
    result = unavailable_assessment()
    assert result.risk_level == 'unknown'
    assert result.classification == 'uncertain'
    assert not result.indicators
    assert validate_classification(result.model_dump_json(), screened_message=MESSAGE) == result


def test_potentially_legitimate():
    data = payload() | {
        'classification': 'potentially_legitimate', 'risk_level': 'low',
        'scam_types': [], 'indicators': [],
    }
    assert validate(data).risk_level == 'low'


def test_multiple_scam_types():
    assert len(validate(payload() | {'scam_types': ['phishing', 'credential_theft']}).scam_types) == 2
