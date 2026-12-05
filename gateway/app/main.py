"""FastAPI application factory and lifespan wiring."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import cast

import httpx
from fastapi import FastAPI, Request

from app.core.config import Settings, get_settings
from app.core.middleware import RequestIDMiddleware
from app.db.health import router as readiness_router
from app.observability import metrics as metrics_module
from app.observability.logging import configure_logging
from app.providers.registry import load_builtin_providers

API_TITLE = "Multi-Modal LLM Gateway"
API_VERSION = "0.1.0"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Own process-wide resources for the duration of the application."""
    settings: Settings = app.state.settings
    configure_logging(settings.log_level)
    load_builtin_providers()

    limits = httpx.Limits(max_connections=100, max_keepalive_connections=20)
    async with httpx.AsyncClient(limits=limits, timeout=settings.default_timeout_s) as client:
        app.state.http_client = client
        yield


def get_http_client(request: Request) -> httpx.AsyncClient:
    """FastAPI dependency returning the shared upstream HTTP client."""
    return cast(httpx.AsyncClient, request.app.state.http_client)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the ASGI application.

    Passing ``settings`` is mainly useful in tests; production relies on the
    environment via :func:`get_settings`.
    """
    resolved = settings or get_settings()
    # Native FastAPI telemetry stays off until GW-109 wires OpenTelemetry
    # explicitly behind a feature flag.
    app = FastAPI(
        title=API_TITLE,
        version=API_VERSION,
        lifespan=lifespan,
        telemetry={"tracing": False, "logs": False, "metrics": False},
    )
    app.state.settings = resolved
    app.add_middleware(RequestIDMiddleware)

    @app.get("/health", tags=["ops"])
    async def health() -> dict[str, str]:
        """Liveness probe."""
        return {"status": "ok"}

    app.include_router(readiness_router)
    if resolved.metrics_enabled:
        app.include_router(metrics_module.router)

    return app


app = create_app()
