"""Unified error envelopes and exception handlers for the HTTP API.

Every error the gateway returns uses :class:`~app.schemas.ErrorResponse`; the
handlers below keep FastAPI's default ``{"detail": ...}`` shape out of public
responses while preserving validation messages for clients.
"""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.observability.logging import get_request_id
from app.schemas import ErrorResponse, FallbackAttempt

__all__ = [
    "error_response",
    "http_exception_handler",
    "install_exception_handlers",
    "validation_exception_handler",
]


def error_response(
    *,
    status_code: int,
    code: str,
    message: str,
    request_id: str | None = None,
    fallback_trace: list[FallbackAttempt] | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    """Build a JSON response whose body is a unified ``ErrorResponse``."""
    body = ErrorResponse(
        code=code,
        message=message,
        request_id=request_id or get_request_id(),
        fallback_trace=fallback_trace or [],
    )
    return JSONResponse(
        status_code=status_code,
        content=body.model_dump(mode="json"),
        headers=headers,
    )


def _http_detail(detail: Any) -> tuple[str, str, str | None, list[FallbackAttempt]]:
    """Normalize an ``HTTPException.detail`` value into error fields."""
    if isinstance(detail, dict):
        code = str(detail.get("code") or "http_error")
        message = str(detail.get("message") or code)
        request_id = detail.get("request_id")
        raw_trace = detail.get("fallback_trace")
        trace: list[FallbackAttempt] = []
        if isinstance(raw_trace, list):
            for item in raw_trace:
                try:
                    trace.append(FallbackAttempt.model_validate(item))
                except Exception:
                    continue
        return code, message, str(request_id) if request_id else None, trace
    if isinstance(detail, str) and detail.strip():
        return "http_error", detail.strip(), None, []
    return "http_error", "request failed", None, []


async def http_exception_handler(request: Request, exc: Exception) -> JSONResponse:  # noqa: ARG001
    """Render FastAPI ``HTTPException`` values as unified error envelopes."""
    if not isinstance(exc, HTTPException):  # pragma: no cover - defensive
        return error_response(status_code=500, code="internal_error", message="internal error")

    code, message, request_id, trace = _http_detail(exc.detail)
    return error_response(
        status_code=exc.status_code,
        code=code,
        message=message,
        request_id=request_id,
        fallback_trace=trace,
        headers=dict(exc.headers) if exc.headers else None,
    )


async def validation_exception_handler(
    request: Request,  # noqa: ARG001
    exc: Exception,
) -> JSONResponse:
    """Render request validation failures as a unified 422 error."""
    if isinstance(exc, RequestValidationError):
        parts = []
        for error in exc.errors():
            location = ".".join(str(item) for item in error.get("loc", ()))
            message = str(error.get("msg", "invalid value"))
            parts.append(f"{location}: {message}" if location else message)
        detail = "; ".join(parts) or "request validation failed"
    else:  # pragma: no cover - defensive
        detail = "request validation failed"
    return error_response(status_code=422, code="validation_error", message=detail)


def install_exception_handlers(app: FastAPI) -> None:
    """Register the unified handlers on ``app``."""
    app.add_exception_handler(HTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_exception_handler)
