"""Provider error taxonomy and HTTP error mapping.

Every adapter raises these errors so the executor can apply one set of retry
and fallback rules. Error messages never include credentials or raw provider
bodies: the body is kept on ``ProviderError.detail`` after redaction.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

import httpx

_MAX_DETAIL = 300

_REDACTION_PATTERNS = (
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-]+"),
    re.compile(r"\bsk-[A-Za-z0-9_\-]{6,}"),
    re.compile(r"\bgw_[A-Za-z0-9_\-]{6,}"),
    re.compile(r"(?i)\b(api[_-]?key|secret|token|authorization)\b\s*[=:]\s*[^\s,;&\"'}]+"),
)

_CONTENT_FILTER_MARKERS = (
    "content_filter",
    "content filter",
    "content_filtered",
    "safety",
    "safe",
    "blocked",
    "responsibleaipolicy",
    "policy violation",
)


def redact_text(text: str) -> str:
    """Remove anything that looks like a credential from ``text``."""
    redacted = text
    for pattern in _REDACTION_PATTERNS:
        redacted = pattern.sub("***", redacted)
    return redacted


def _truncate(text: str) -> str:
    cleaned = redact_text(text.strip().replace("\n", " "))
    return cleaned[:_MAX_DETAIL]


class ProviderError(Exception):
    """Base class for all provider failures."""

    retryable: bool = False
    status_code: int | None = None
    default_message: str = "provider error"

    def __init__(
        self,
        message: str | None = None,
        *,
        provider: str | None = None,
        status_code: int | None = None,
        retry_after: float | None = None,
        detail: str | None = None,
    ) -> None:
        self.message = message or self.default_message
        self.provider = provider
        self.detail = detail
        if status_code is not None:
            self.status_code = status_code
        self.retry_after = retry_after
        super().__init__(self.message)

    def __str__(self) -> str:
        prefix = f"{self.provider}: " if self.provider else ""
        return f"{prefix}{self.message}"

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(message={self.message!r}, provider={self.provider!r}, "
            f"status_code={self.status_code!r}, retryable={self.retryable!r})"
        )


class RateLimitError(ProviderError):
    """The provider asked us to slow down (HTTP 429)."""

    retryable = True
    status_code = 429
    default_message = "rate limited"


class ProviderTimeoutError(ProviderError):
    """The provider did not answer within the configured timeout."""

    retryable = True
    status_code = 504
    default_message = "provider request timed out"


class AuthError(ProviderError):
    """The credential was rejected or lacks permission."""

    retryable = False
    status_code = 401
    default_message = "authentication failed"


class BadRequestError(ProviderError):
    """The provider rejected the request payload."""

    retryable = False
    status_code = 400
    default_message = "bad request"


class ContentFilterError(ProviderError):
    """The provider blocked the prompt or response for safety reasons."""

    retryable = False
    status_code = 400
    default_message = "content filtered"


class ServerError(ProviderError):
    """The provider returned a server-side failure (HTTP 5xx)."""

    retryable = True
    status_code = 500
    default_message = "provider server error"


class NetworkError(ProviderError):
    """A connection-level failure occurred before a response was received."""

    retryable = True
    default_message = "provider connection error"


def _retry_after_seconds(response: httpx.Response) -> float | None:
    """Parse ``Retry-After`` as delta-seconds or an HTTP date."""
    raw = response.headers.get("retry-after")
    if raw is None:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        pass

    try:
        when = parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, (when - datetime.now(UTC)).total_seconds())


def _response_body(response: httpx.Response, body: str | None) -> str:
    if body is not None:
        return body
    try:
        return response.text
    except httpx.ResponseNotRead:
        return ""


def _looks_like_content_filter(detail: str) -> bool:
    lowered = detail.lower()
    return any(marker in lowered for marker in _CONTENT_FILTER_MARKERS)


def error_from_response(
    response: httpx.Response,
    provider: str,
    *,
    body: str | None = None,
    content_filter: bool | None = None,
) -> ProviderError:
    """Map a non-2xx HTTP response to the provider error taxonomy.

    ``body`` avoids reading an unread streaming response. ``content_filter``
    overrides heuristic detection for a 400/422 response.
    """
    status = response.status_code
    retry_after = _retry_after_seconds(response)
    detail = _truncate(_response_body(response, body))
    message = f"HTTP {status}"

    is_filter = (
        content_filter
        if content_filter is not None
        else (status in (400, 422) and _looks_like_content_filter(detail))
    )

    if status == 429:
        return RateLimitError(message, provider=provider, retry_after=retry_after, detail=detail)
    if status in (401, 403):
        return AuthError(message, provider=provider, status_code=status, detail=detail)
    if is_filter:
        return ContentFilterError(message, provider=provider, status_code=status, detail=detail)
    if status == 400 or status == 422:
        return BadRequestError(message, provider=provider, status_code=status, detail=detail)
    if status >= 500:
        return ServerError(
            message, provider=provider, status_code=status, retry_after=retry_after, detail=detail
        )
    return BadRequestError(message, provider=provider, status_code=status, detail=detail)


def error_from_exception(exc: Exception, provider: str) -> ProviderError:
    """Map an ``httpx`` transport exception to the provider error taxonomy."""
    if isinstance(exc, httpx.TimeoutException):
        return ProviderTimeoutError(provider=provider)
    if isinstance(exc, httpx.HTTPStatusError):
        return error_from_response(exc.response, provider)
    if isinstance(exc, httpx.RequestError):
        return NetworkError(_truncate(str(exc)), provider=provider)
    return ProviderError(_truncate(str(exc)), provider=provider)


def ensure_provider_error(exc: Exception, provider: str) -> ProviderError:
    """Return ``exc`` unchanged when it already is a provider error."""
    if isinstance(exc, ProviderError):
        return exc
    return error_from_exception(exc, provider)


def redact_secret(
    error: ProviderError,
    secret: str | None,
    *,
    replacement: str = "***",
) -> ProviderError:
    """Remove a known credential from the message and stored detail."""
    if not secret:
        return error
    if secret in error.message:
        error.message = error.message.replace(secret, replacement)
        error.args = (error.message,)
    if error.detail:
        error.detail = error.detail.replace(secret, replacement)
    return error


__all__ = [
    "AuthError",
    "BadRequestError",
    "ContentFilterError",
    "NetworkError",
    "ProviderError",
    "ProviderTimeoutError",
    "RateLimitError",
    "ServerError",
    "ensure_provider_error",
    "error_from_exception",
    "error_from_response",
    "redact_secret",
    "redact_text",
]
