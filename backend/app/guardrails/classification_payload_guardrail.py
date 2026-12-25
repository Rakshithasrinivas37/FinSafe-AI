import json
import re
import unicodedata

from backend.app.services.privacy.numeric_validation import (
    NumericValidationError,
    validate_authorized_numbers,
)
from backend.app.services.privacy.redaction_service import (
    redact_message,
    redact_with_authorized_positions,
)


class ClassificationPayloadError(ValueError):
    """Outbound content failed screening."""


RESIDUAL = re.compile(
    r"@|https?\s*:|www\.|"
    r"\b[\w-]+\.(?:com|net|org|io|sg|in|co)\b",
    re.IGNORECASE,
)


def validate_residual_content(
    screened: str,
) -> None:

    normalized = unicodedata.normalize(
        "NFKC",
        screened,
    )

    if RESIDUAL.search(normalized) or any(
        unicodedata.category(character)
        in {"Cf", "Cs"}
        for character in normalized
    ):
        raise ClassificationPayloadError(
            "Residual sensitive content suspected."
        )


def prepare_classification_payload(
    message: str,
    *,
    context_aware: bool = False,
) -> tuple[str, str]:

    if (
        not isinstance(message, str)
        or not message.strip()
        or len(message) > 2000
    ):
        raise ClassificationPayloadError(
            "Invalid input."
        )

    if context_aware:
        screened, authorized_positions = (
            redact_with_authorized_positions(message)
        )

    else:
        screened = redact_message(message)

        screened = re.sub(
            r"\[URL_\d+\]",
            "[URL]",
            screened,
        )

        authorized_positions = frozenset()

    if (
        not isinstance(screened, str)
        or not screened.strip()
        or len(screened) > 8192
    ):
        raise ClassificationPayloadError(
            "Invalid screened input."
        )

    try:
        validate_authorized_numbers(
            screened,
            authorized_positions,
        )

    except NumericValidationError as exc:
        raise ClassificationPayloadError(
            "Numerical privacy validation failed."
        ) from exc

    validate_residual_content(screened)

    payload = json.dumps(
        {"message": screened},
        ensure_ascii=True,
        allow_nan=False,
    )

    if len(payload.encode("utf-8")) > 32768:
        raise ClassificationPayloadError(
            "Payload exceeds limit."
        )

    return screened, payload