
from urllib.parse import urlsplit

from backend.app.schemas.url import ParsedURL


def parse_url(url: str) -> ParsedURL | None:
    """Parse a URL without making network requests."""

    original_url = url
    url = url.strip()

    has_explicit_scheme = True

    # Add an assumed scheme for www-prefixed URLs.
    if url.lower().startswith("www."):
        url = f"https://{url}"
        has_explicit_scheme = False

    try:
        parsed = urlsplit(url)

        if parsed.scheme.lower() not in {"http", "https"}:
            return None

        if not parsed.hostname:
            return None

        return ParsedURL(
            original_url=original_url,
            scheme=parsed.scheme.lower(),
            hostname=parsed.hostname,
            port=parsed.port,
            path=parsed.path,
            query=parsed.query,
            fragment=parsed.fragment,
            has_userinfo=(
                parsed.username is not None
                or parsed.password is not None
            ),
            has_explicit_scheme=has_explicit_scheme,
        )

    except ValueError:
        return None
