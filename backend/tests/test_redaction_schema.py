from dataclasses import FrozenInstanceError

import pytest

from backend.app.schemas.redaction import DetectedSpan


def test_valid_detected_span():
    span = DetectedSpan(
        start=0,
        end=6,
        category="CREDENTIAL",
    )

    assert span.start == 0
    assert span.end == 6
    assert span.category == "CREDENTIAL"


@pytest.mark.parametrize(
    "start,end,category",
    [
        (-1, 6, "CREDENTIAL"),
        (5, 5, "NUMBER"),
        (10, 5, "AMOUNT"),
        (0, 5, ""),
        (0, 5, "   "),
    ],
)
def test_invalid_detected_span(start, end, category):
    with pytest.raises(ValueError):
        DetectedSpan(
            start=start,
            end=end,
            category=category,
        )


def test_detected_span_is_immutable():
    span = DetectedSpan(
        start=0,
        end=6,
        category="CREDENTIAL",
    )

    with pytest.raises(FrozenInstanceError):
        span.start = 10


def test_detected_span_equality():
    first = DetectedSpan(0, 6, "CREDENTIAL")
    second = DetectedSpan(0, 6, "CREDENTIAL")

    assert first == second