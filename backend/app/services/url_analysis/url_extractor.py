import re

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


def extract_urls(message: str) -> list[str]:
    """Extract HTTP, HTTPS and www-prefixed URLs."""

    urls = []

    for match in URL_PATTERN.finditer(message):
        url = trim_trailing_punctuation(match.group())

        if url:
            urls.append(url)

    return urls
