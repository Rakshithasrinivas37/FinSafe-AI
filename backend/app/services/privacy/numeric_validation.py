import re
import unicodedata

NUMERIC_PATTERN = re.compile(r"[0-9]+")


class NumericValidationError(ValueError):
    """Unauthorized numerical content detected."""


def validate_authorized_numbers(
    screened: str,
    authorized_positions: frozenset[int],
) -> None:
    """Validate remaining numerical content by position."""

    if any(
        type(position) is not int
        or position < 0
        or position >= len(screened)
        for position in authorized_positions
    ):
        raise NumericValidationError(
            "Invalid authorization positions."
        )

    for position, character in enumerate(screened):
        normalized = unicodedata.normalize(
            "NFKC",
            character,
        )

        contains_numeric = any(
            value.isnumeric()
            for value in normalized
        )

        if not (
            character.isnumeric()
            or contains_numeric
        ):
            continue

        # Only explicitly authorized ASCII digits
        # are eligible for preservation.
        if (
            character not in "0123456789"
            or position not in authorized_positions
        ):
            raise NumericValidationError(
                "Unauthorized numerical content."
            )

    # A complete numerical run must be authorized.
    for match in NUMERIC_PATTERN.finditer(screened):
        if not all(
            position in authorized_positions
            for position in range(
                match.start(),
                match.end(),
            )
        ):
            raise NumericValidationError(
                "Partially authorized number."
            )

    normalized_screened = unicodedata.normalize(
        "NFKC",
        screened,
    )

    original_numbers = [
        character
        for character in screened
        if character.isnumeric()
    ]

    normalized_numbers = [
        character
        for character in normalized_screened
        if character.isnumeric()
    ]

    if original_numbers != normalized_numbers:
        raise NumericValidationError(
            "Numerical normalization mismatch."
        )