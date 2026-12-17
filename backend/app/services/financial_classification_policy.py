from pydantic import ValidationError

from backend.app.schemas.financial_classification import FinancialClassification

MAX_SCREENED_MESSAGE_LENGTH = 8192
MAX_RESPONSE_BYTES = 65536


class ClassificationPolicyError(ValueError):
    """Classification output cannot be accepted."""

    def __init__(self, reason, error_types=()):
        super().__init__(reason)
        self.reason = reason
        self.error_types = error_types


def validate_classification(
    response_json: str, *, screened_message: str,
) -> FinancialClassification:
    """Validate untrusted model JSON and exact evidence quotations locally."""
    if not isinstance(screened_message, str) or not screened_message.strip():
        raise ClassificationPolicyError('invalid_screened_message')
    if len(screened_message) > MAX_SCREENED_MESSAGE_LENGTH:
        raise ClassificationPolicyError('invalid_screened_message')
    if not isinstance(response_json, str) or not response_json.strip():
        raise ClassificationPolicyError('empty_response')
    try:
        if len(response_json.encode('utf-8')) > MAX_RESPONSE_BYTES:
            raise ClassificationPolicyError('response_size_exceeded')
        result = FinancialClassification.model_validate_json(response_json)
    except ValidationError as exc:
        types = tuple(sorted({item['type'] for item in exc.errors(include_input=False, include_context=False, include_url=False)}))
        reason = 'invalid_json' if 'json_invalid' in types else 'schema_validation_failed'
        raise ClassificationPolicyError(reason, types) from None
    except UnicodeError:
        raise ClassificationPolicyError('invalid_json') from None
    if any(item.evidence not in screened_message for item in result.indicators):
        raise ClassificationPolicyError('ungrounded_evidence')
    return result


def unavailable_assessment() -> FinancialClassification:
    """Explicit fallback; never silently classify an analysis failure as low risk."""
    return FinancialClassification(
        classification='uncertain', risk_level='unknown', scam_types=(), indicators=(),
        summary='A reliable semantic assessment could not be completed.',
        recommended_actions=('Verify the request independently before acting.',),
        limitations=('Semantic analysis was unavailable.',),
    )