"""Error taxonomy and HTTP mapping tests."""

from __future__ import annotations

import httpx
import pytest

from app.providers.base import Credentials
from app.providers.errors import (
    AuthError,
    BadRequestError,
    ContentFilterError,
    NetworkError,
    ProviderError,
    ProviderTimeoutError,
    RateLimitError,
    ServerError,
    ensure_provider_error,
    error_from_exception,
    error_from_response,
)

REQUEST = httpx.Request("POST", "https://provider.example/v1/chat")


def response(status: int, body: str = "error", **headers: str) -> httpx.Response:
    return httpx.Response(status, text=body, headers=headers, request=REQUEST)


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (400, BadRequestError),
        (401, AuthError),
        (403, AuthError),
        (422, BadRequestError),
        (429, RateLimitError),
        (500, ServerError),
        (503, ServerError),
    ],
)
def test_status_mapping(status: int, expected: type[ProviderError]) -> None:
    error = error_from_response(response(status), "openai")
    assert type(error) is expected
    assert error.provider == "openai"
    assert error.status_code == status


def test_rate_limit_retry_after_is_parsed() -> None:
    error = error_from_response(response(429, **{"Retry-After": "3.5"}), "openai")
    assert isinstance(error, RateLimitError)
    assert error.retryable is True
    assert error.retry_after == 3.5


def test_invalid_retry_after_is_ignored() -> None:
    error = error_from_response(response(429, **{"Retry-After": "soon"}), "openai")
    assert isinstance(error, RateLimitError)
    assert error.retry_after is None


def test_http_date_retry_after_is_parsed() -> None:
    error = error_from_response(
        response(429, **{"Retry-After": "Wed, 21 Oct 2099 07:28:00 GMT"}),
        "openai",
    )
    assert isinstance(error, RateLimitError)
    assert error.retry_after is not None
    assert error.retry_after > 0


def test_server_error_carries_retry_after() -> None:
    error = error_from_response(response(503, **{"Retry-After": "2"}), "openai")
    assert isinstance(error, ServerError)
    assert error.retry_after == 2.0


def test_error_detail_is_redacted() -> None:
    body = "upstream said Authorization: Bearer sk-super-secret-1234 was rejected"
    error = error_from_response(response(401, body=body), "openai")
    assert error.detail is not None
    assert "sk-super-secret-1234" not in error.detail
    assert "Bearer" not in error.detail
    assert "sk-super-secret-1234" not in str(error)


def test_unread_streaming_error_body_does_not_raise() -> None:
    unread = httpx.Response(
        500,
        stream=httpx.ByteStream(b"unread provider body"),
        request=REQUEST,
    )
    assert not unread.is_closed
    error = error_from_response(unread, "openai")
    assert isinstance(error, ServerError)
    assert error.detail == ""


def test_retryable_flags() -> None:
    assert RateLimitError().retryable is True
    assert ProviderTimeoutError().retryable is True
    assert ServerError().retryable is True
    assert NetworkError().retryable is True
    assert AuthError().retryable is False
    assert BadRequestError().retryable is False
    assert ContentFilterError().retryable is False


def test_timeout_and_connection_mapping() -> None:
    timeout = httpx.ReadTimeout("timed out", request=REQUEST)
    connect = httpx.ConnectError("no route", request=REQUEST)

    assert isinstance(error_from_exception(timeout, "openai"), ProviderTimeoutError)
    assert isinstance(error_from_exception(connect, "openai"), NetworkError)


def test_http_status_error_maps_to_taxonomy() -> None:
    exc = httpx.HTTPStatusError("bad", request=REQUEST, response=response(401))
    assert isinstance(error_from_exception(exc, "anthropic"), AuthError)


def test_existing_provider_error_is_preserved() -> None:
    original = ContentFilterError("blocked", provider="gemini")
    assert ensure_provider_error(original, "gemini") is original


def test_unknown_exception_becomes_generic_provider_error() -> None:
    error = ensure_provider_error(ValueError("boom"), "mistral")
    assert type(error) is ProviderError
    assert "boom" in str(error)


def test_credentials_repr_never_leaks_key() -> None:
    creds = Credentials(api_key="sk-super-secret-1234", base_url="https://x")
    assert "sk-super-secret" not in repr(creds)
    assert "sk-super-secret" not in str(creds)
    assert "1234" in repr(creds)


def test_credentials_repr_masks_short_keys_entirely() -> None:
    creds = Credentials(api_key="short")
    assert "short" not in repr(creds)
    assert "****" in repr(creds)
