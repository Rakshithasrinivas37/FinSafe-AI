import re
from dataclasses import dataclass

URL_PATTERN = re.compile(
    r"\b(?:https?://|www\.)[^\s<>\"']+",
    flags=re.IGNORECASE,
)

TRAILING_PUNCTUATION = ".,!?;:"

CLOSING_DELIMITERS = {
    ")": "(",
    "]": "[",
    "}": "{",
}


@dataclass(frozen=True)
class URLSpan:
    url: str
    start: int
    end: int
    raw_end: int


def trim_trailing_punctuation(url: str) -> str:
    """Remove trailing punctuation while preserving balanced delimiters."""

    while url:
        last_character = url[-1]

        # Remove ordinary trailing punctuation.
        if last_character in TRAILING_PUNCTUATION:
            url = url[:-1]
            continue

        # Remove unmatched closing delimiters.
        if last_character in CLOSING_DELIMITERS:
            opening_delimiter = CLOSING_DELIMITERS[
                last_character
            ]

            opening_count = url.count(opening_delimiter)
            closing_count = url.count(last_character)

            if closing_count > opening_count:
                url = url[:-1]
                continue

        break

    return url


def extract_url_spans(message: str) -> list[URLSpan]:
    """Extract URLs with their original character positions."""

    spans = []

    for match in URL_PATTERN.finditer(message):
        url = trim_trailing_punctuation(match.group())

        if not url:
            continue

        start = match.start()

        spans.append(
            URLSpan(
                url=url,
                start=start,
                end=start + len(url),
                raw_end=match.end(),
            )
        )

    return spans


def extract_urls(message: str) -> list[str]:
    """Extract URLs from a message."""

    return [
        span.url
        for span in extract_url_spans(message)
    ]
