import json
import re
import unicodedata

from backend.app.services.privacy.redaction_service import redact_message


class ClassificationPayloadError(ValueError):
    """Outbound content failed screening."""


# Conservative residual checks, not an anonymization guarantee.
RESIDUAL = re.compile(r'\d|@|https?\s*:|www\.|\b[\w-]+\.(?:com|net|org|io|sg|in|co)\b', re.IGNORECASE)


def prepare_classification_payload(message: str) -> tuple[str, str]:
    if not isinstance(message, str) or not message.strip() or len(message) > 2000:
        raise ClassificationPayloadError('Invalid input.')
    screened = redact_message(message)
    if not isinstance(screened, str) or not screened.strip() or len(screened) > 8192:
        raise ClassificationPayloadError('Invalid screened input.')
    # Numbered URL placeholders are generated locally; remove their indices.
    screened = re.sub(r'\[URL_\d+\]', '[URL]', screened)
    normalized = unicodedata.normalize('NFKC', screened)
    if RESIDUAL.search(normalized) or any(
        unicodedata.category(c) in {'Cf', 'Cs'} for c in normalized
    ):
        raise ClassificationPayloadError('Residual sensitive content suspected.')
    payload = json.dumps({'message': screened}, ensure_ascii=True)
    if len(payload.encode('utf-8')) > 32768:
        raise ClassificationPayloadError('Payload exceeds limit.')
    return screened, payload
