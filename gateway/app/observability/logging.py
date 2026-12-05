"""Structured JSON logging and request-scoped correlation ids.

Every log record emitted through :mod:`structlog` carries the request id that
:class:`app.core.middleware.RequestIDMiddleware` binds for the current request.
"""

from __future__ import annotations

import logging
from contextvars import ContextVar
from typing import Any
from uuid import uuid4

import structlog
from structlog.typing import EventDict, WrappedLogger

__all__ = [
    "bind_request_id",
    "clear_request_id",
    "configure_logging",
    "get_request_id",
    "request_id_var",
]

request_id_var: ContextVar[str | None] = ContextVar("request_id", default=None)


def _add_request_id(logger: WrappedLogger, method_name: str, event_dict: EventDict) -> EventDict:
    """Attach the context-local request id to every event."""
    request_id = request_id_var.get()
    if request_id is not None:
        event_dict.setdefault("request_id", request_id)
    return event_dict


def _resolve_level(level: str) -> int:
    resolved = logging.getLevelName(level.strip().upper())
    return resolved if isinstance(resolved, int) else logging.INFO


def configure_logging(level: str) -> None:
    """Configure structlog to emit one JSON object per line."""
    log_level = _resolve_level(level)

    # Set the stdlib level without replacing existing handlers (uvicorn, pytest
    # capture, etc.); structlog emits its own JSON lines.
    logging.getLogger().setLevel(log_level)

    structlog.configure(
        processors=[
            _add_request_id,
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=False,
    )


def bind_request_id(request_id: str | None = None) -> str:
    """Bind ``request_id`` to the current context, generating one when absent."""
    resolved = request_id.strip() if request_id and request_id.strip() else uuid4().hex
    request_id_var.set(resolved)
    return resolved


def get_request_id() -> str | None:
    """Return the request id bound to the current context, if any."""
    return request_id_var.get()


def clear_request_id() -> None:
    """Remove the request id from the current context."""
    request_id_var.set(None)


def get_logger(name: str | None = None) -> Any:
    """Return a structlog logger; thin wrapper to keep call sites uniform."""
    return structlog.get_logger(name)
