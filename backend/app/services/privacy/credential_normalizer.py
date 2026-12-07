import re

from backend.app.services.privacy.constants import (
    NUMERIC_CREDENTIAL_KEYWORDS,
)


def normalize_credential_value(
    keyword: str,
    value: str,
) -> str:
    """Determine natural language credential boundaries."""

    normalized_keyword = re.sub(
        r"[\s_-]+",
        " ",
        keyword.casefold(),
    )

    if normalized_keyword in NUMERIC_CREDENTIAL_KEYWORDS:
        candidate = value.rstrip(".!?")

        if candidate.isascii() and candidate.isdigit():
            return candidate

    # Preserve likely sentence-ending full stops.
    return value.rstrip(".")