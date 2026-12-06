from backend.app.services.privacy.constants import (
    DURATION_UNIT_SECONDS,
)
from backend.app.services.privacy.patterns import (
    DURATION_VALUE_PATTERN,
)


def normalize_duration(value: str) -> int | None:

    match = DURATION_VALUE_PATTERN.fullmatch(
        value.strip()
    )

    if not match:
        return None

    quantity = int(match.group("value"))
    unit = match.group("unit").lower().rstrip("s")

    return quantity * DURATION_UNIT_SECONDS[unit]


def classify_duration(value: str) -> str:

    seconds = normalize_duration(value)

    if seconds is None or seconds <= 0:
        return "[DURATION]"

    if seconds <= 300:
        return "[IMMEDIATE_DURATION]"

    if seconds <= 3600:
        return "[SHORT_DURATION]"

    if seconds <= 86400:
        return "[MEDIUM_DURATION]"

    return "[LONG_DURATION]"