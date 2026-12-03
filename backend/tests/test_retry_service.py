
from unittest.mock import Mock

import httpx
import pytest

from backend.app.services.llm import retry_service


def create_response(status_code, headers=None):

    return httpx.Response(
        status_code=status_code,
        headers=headers,
        request=httpx.Request(
            "POST",
            "https://example.com/api",
        ),
    )


@pytest.fixture
def mock_sleep(monkeypatch):

    mocked_sleep = Mock()

    monkeypatch.setattr(
        retry_service,
        "sleep",
        mocked_sleep,
    )

    return mocked_sleep


def test_success_without_retry(mock_sleep):

    request = Mock(
        return_value=create_response(200)
    )

    response = retry_service.execute_with_retry(
        request
    )

    assert response.status_code == 200
    assert request.call_count == 1
    mock_sleep.assert_not_called()


def test_success_after_rate_limit(mock_sleep):

    request = Mock(
        side_effect=[
            create_response(429),
            create_response(200),
        ]
    )

    response = retry_service.execute_with_retry(
        request
    )

    assert response.status_code == 200
    assert request.call_count == 2
    mock_sleep.assert_called_once_with(1.0)


def test_exponential_backoff(mock_sleep):

    request = Mock(
        side_effect=[
            create_response(429),
            create_response(429),
            create_response(200),
        ]
    )

    response = retry_service.execute_with_retry(
        request
    )

    assert response.status_code == 200
    assert request.call_count == 3

    delays = [
        call.args[0]
        for call in mock_sleep.call_args_list
    ]

    assert delays == [1.0, 2.0]


def test_retry_attempts_exhausted(mock_sleep):

    request = Mock(
        return_value=create_response(429)
    )

    with pytest.raises(httpx.HTTPStatusError):

        retry_service.execute_with_retry(request)

    assert request.call_count == 3
    assert mock_sleep.call_count == 2


@pytest.mark.parametrize(
    "status_code",
    [400, 401, 403, 404, 422],
)
def test_non_retryable_errors(
    status_code,
    mock_sleep,
):

    request = Mock(
        return_value=create_response(status_code)
    )

    with pytest.raises(httpx.HTTPStatusError):

        retry_service.execute_with_retry(request)

    assert request.call_count == 1
    mock_sleep.assert_not_called()


@pytest.mark.parametrize(
    "status_code",
    [500, 502, 503, 504],
)
def test_retryable_server_errors(
    status_code,
    mock_sleep,
):

    request = Mock(
        side_effect=[
            create_response(status_code),
            create_response(200),
        ]
    )

    response = retry_service.execute_with_retry(
        request
    )

    assert response.status_code == 200
    assert request.call_count == 2
    mock_sleep.assert_called_once_with(1.0)


def test_retry_after_header(mock_sleep):

    request = Mock(
        side_effect=[
            create_response(
                429,
                headers={"Retry-After": "5"},
            ),
            create_response(200),
        ]
    )

    response = retry_service.execute_with_retry(
        request
    )

    assert response.status_code == 200
    mock_sleep.assert_called_once_with(5.0)


def test_retry_delay_exceeds_budget(mock_sleep):

    request = Mock(
        return_value=create_response(
            429,
            headers={"Retry-After": "60"},
        )
    )

    with pytest.raises(httpx.HTTPStatusError):

        retry_service.execute_with_retry(request)

    assert request.call_count == 1
    mock_sleep.assert_not_called()


def test_invalid_retry_after_header(mock_sleep):

    request = Mock(
        side_effect=[
            create_response(
                429,
                headers={"Retry-After": "invalid"},
            ),
            create_response(200),
        ]
    )

    response = retry_service.execute_with_retry(
        request
    )

    assert response.status_code == 200
    mock_sleep.assert_called_once_with(1.0)
