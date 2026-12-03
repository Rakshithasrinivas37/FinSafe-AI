import logging
from collections.abc import Callable
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from time import sleep

import httpx

logger = logging.getLogger(__name__)

MAX_ATTEMPTS = 3
INITIAL_DELAY = 1.0
MAX_RETRY_DELAY = 10.0

RETRYABLE_STATUS_CODES = frozenset({
    429,
    500,
    502,
    503,
    504,
})


def get_retry_after(
    response: httpx.Response,
) -> float | None:

    retry_after = response.headers.get("Retry-After")

    if retry_after is None:
        return None

    # Retry-After can contain a number of seconds.
    if retry_after.isascii() and retry_after.isdigit():
        return float(retry_after)

    # Retry-After can also contain an HTTP date.
    try:
        retry_date = parsedate_to_datetime(retry_after)

        if retry_date.tzinfo is None:
            retry_date = retry_date.replace(
                tzinfo=UTC
            )

        now = datetime.now(UTC)

        return max(
            0.0,
            (retry_date - now).total_seconds(),
        )

    except (TypeError, ValueError, OverflowError):
        return None


def calculate_retry_delay(
    retry_number: int,
    response: httpx.Response,
) -> float:

    exponential_delay = (
        INITIAL_DELAY * (2 ** (retry_number - 1))
    )

    retry_after = get_retry_after(response)

    if retry_after is not None:
        return max(exponential_delay, retry_after)

    return exponential_delay



def execute_with_retry(
    request_function: Callable[[], httpx.Response],
) -> httpx.Response:

    for attempt in range(1, MAX_ATTEMPTS + 1):

        response = request_function()

        try:
            response.raise_for_status()

            if attempt > 1:
                logger.info(
                    "HTTP request succeeded on attempt %d/%d.",
                    attempt,
                    MAX_ATTEMPTS,
                )

            return response

        except httpx.HTTPStatusError:

            status_code = response.status_code

            if status_code not in RETRYABLE_STATUS_CODES:
                raise

            if attempt == MAX_ATTEMPTS:
                logger.warning(
                    "Retry attempts exhausted. "
                    "HTTP status: %d. Attempts: %d.",
                    status_code,
                    attempt,
                )
                raise

            delay = calculate_retry_delay(
                retry_number=attempt,
                response=response,
            )

            if delay > MAX_RETRY_DELAY:
                logger.warning(
                    "Retry skipped because required delay "
                    "%.2f seconds exceeds the limit "
                    "of %.2f seconds. HTTP status: %d.",
                    delay,
                    MAX_RETRY_DELAY,
                    status_code,
                )
                raise

            logger.warning(
                "HTTP %d received on attempt %d/%d. "
                "Retrying in %.2f seconds.",
                status_code,
                attempt,
                MAX_ATTEMPTS,
                delay,
            )

            sleep(delay)

    raise RuntimeError("Unexpected retry execution state.")
