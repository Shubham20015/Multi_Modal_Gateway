"""Optional OpenTelemetry tracing.

The OpenTelemetry SDK is an optional dependency. Importing this module is
always safe: when tracing is disabled or the packages are not installed,
:func:`configure_tracing` returns ``False`` and :func:`get_tracer` returns a
no-op tracer whose spans do nothing.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from importlib import import_module
from typing import Protocol, cast

__all__ = [
    "Span",
    "Tracer",
    "configure_tracing",
    "get_tracer",
    "is_tracing_available",
    "tracing_enabled",
]

_TRUTHY = {"1", "true", "yes", "on"}
_DEFAULT_SERVICE_NAME = "multi-modal-gateway"


class Span(Protocol):
    """Minimal span surface used by gateway code."""

    def set_attribute(self, key: str, value: str | bool | int | float) -> None:
        """Attach an attribute to the span."""

    def record_exception(self, exception: BaseException) -> None:
        """Record an exception on the span."""

    def set_status(self, status: object) -> None:
        """Set the span status."""


class Tracer(Protocol):
    """Minimal tracer surface used by gateway code."""

    def start_as_current_span(self, name: str, **kwargs: object) -> AbstractContextManager[Span]:
        """Start a span and make it current for the context."""


class _NoOpSpan:
    def set_attribute(self, key: str, value: str | bool | int | float) -> None:
        return None

    def record_exception(self, exception: BaseException) -> None:
        return None

    def set_status(self, status: object) -> None:
        return None


class _NoOpTracer:
    @contextmanager
    def start_as_current_span(self, name: str, **kwargs: object) -> Iterator[Span]:
        yield _NoOpSpan()


def tracing_enabled() -> bool:
    """Return whether tracing is enabled through the ``OTEL_ENABLED`` flag."""
    return os.getenv("OTEL_ENABLED", "false").strip().lower() in _TRUTHY


def is_tracing_available() -> bool:
    """Return whether the OpenTelemetry SDK is installed."""
    try:
        return import_module("opentelemetry.sdk.trace") is not None
    except ImportError:
        return False


def configure_tracing(
    *,
    service_name: str = _DEFAULT_SERVICE_NAME,
    enabled: bool | None = None,
) -> bool:
    """Configure a global tracer provider when tracing is enabled.

    Returns ``True`` only when a provider was installed. Missing packages or
    setup failures degrade silently to the no-op path.
    """
    if enabled is None:
        enabled = tracing_enabled()
    if not enabled:
        return False

    try:
        trace = import_module("opentelemetry.trace")
        sdk_resources = import_module("opentelemetry.sdk.resources")
        sdk_trace = import_module("opentelemetry.sdk.trace")
        sdk_export = import_module("opentelemetry.sdk.trace.export")
        otlp = import_module("opentelemetry.exporter.otlp.proto.http.trace_exporter")
    except ImportError:
        return False

    try:
        resource = sdk_resources.Resource.create({"service.name": service_name})
        provider = sdk_trace.TracerProvider(resource=resource)
        exporter = otlp.OTLPSpanExporter()
        provider.add_span_processor(sdk_export.BatchSpanProcessor(exporter))
        trace.set_tracer_provider(provider)
    except Exception:  # pragma: no cover - defensive: never break startup
        return False
    return True


def get_tracer(name: str = _DEFAULT_SERVICE_NAME) -> Tracer:
    """Return a real tracer when available, otherwise a no-op tracer."""
    if not is_tracing_available():
        return _NoOpTracer()
    try:
        trace = import_module("opentelemetry.trace")
    except ImportError:
        return _NoOpTracer()
    return cast(Tracer, trace.get_tracer(name))
