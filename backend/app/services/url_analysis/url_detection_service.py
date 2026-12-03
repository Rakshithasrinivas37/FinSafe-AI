from backend.app.schemas.url_detection import (
    URLDetectionResult,
)
from backend.app.services.url_analysis.url_analyzer import (
    analyze_message_urls,
)
from backend.app.services.url_analysis.url_indicator_service import (
    detect_url_indicators,
)


def detect_message_urls(
    message: str,
) -> list[URLDetectionResult]:
    """Analyze URLs and detect their warning indicators."""

    url_analyses = analyze_message_urls(message)

    results: list[URLDetectionResult] = []

    for analysis in url_analyses:
        indicators = detect_url_indicators(analysis)

        results.append(
            URLDetectionResult(
                analysis=analysis,
                indicators=indicators,
            )
        )

    return results
