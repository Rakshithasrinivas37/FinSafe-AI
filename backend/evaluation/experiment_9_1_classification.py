"""Offline contract smoke check; no model inference or provider calls."""
import json

from backend.app.services.financial_classification_policy import (
    ClassificationPolicyError,
    unavailable_assessment,
    validate_classification,
)


def main():
    message = 'Read the six-digit number back to me.'
    payload = {
        'classification': 'likely_scam', 'risk_level': 'high',
        'scam_types': ['credential_theft'],
        'indicators': [{
            'category': 'sensitive_information_request', 'evidence': message,
            'explanation': 'Possible verification code solicitation.',
        }],
        'summary': 'Potential credential theft.',
        'recommended_actions': ['Verify independently.'],
        'limitations': ['Sender identity has not been verified.'],
    }
    validate_classification(json.dumps(payload), screened_message=message)
    payload['indicators'][0]['evidence'] = 'Fabricated quotation'
    try:
        validate_classification(json.dumps(payload), screened_message=message)
    except ClassificationPolicyError:
        pass
    else:
        raise RuntimeError('Ungrounded evidence was accepted.')
    if unavailable_assessment().risk_level != 'unknown':
        raise RuntimeError('Fallback risk is invalid.')
    print(json.dumps({
        'experiment': '9.1', 'contract_smoke_check': 'PASS',
        'model_inference_performed': False, 'external_llm_called': False,
        'production_approved': False,
    }, indent=2))


if __name__ == '__main__':
    main()
