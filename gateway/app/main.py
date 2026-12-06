"""FastAPI application factory and lifespan wiring."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.api import chat as chat_api
from app.api import models as models_api
from app.api.admin import api_keys as admin_api_keys
from app.api.admin import credentials as admin_credentials
from app.api.admin import models as admin_models
from app.api.admin import pricing as admin_pricing
from app.api.admin import providers as admin_providers
from app.api.admin import usage as admin_usage
from app.api.errors import install_exception_handlers
from app.core.config import Settings, get_settings
from app.core.middleware import RequestIDMiddleware
from app.db.health import router as readiness_router
from app.db.repositories.pricing import DatabasePricingTable
from app.db.repositories.registry import DatabaseModelRegistry, seed_from_yaml
from app.db.session import create_engine, create_session_factory
from app.observability import metrics as metrics_module
from app.observability.logging import configure_logging, get_logger
from app.observability.observers import MetricsObserver
from app.providers.registry import available_providers, create_provider, load_builtin_providers
from app.routing.circuit_breaker import InMemoryCircuitBreaker
from app.routing.router import Router
from app.services.credentials import DatabaseCredentialResolver, seed_platform_credentials
from app.services.executor import Executor
from app.services.logging import RequestLogService

API_TITLE = "Multi-Modal LLM Gateway"
API_VERSION = "0.1.0"

logger = get_logger(__name__)


async def _initialize_services(
    app: FastAPI,
    settings: Settings,
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
) -> None:
    """Seed reference data and build every long-lived service.

    Attributes are installed on ``app.state`` only after the registry and
    pricing snapshots load successfully, so a half-initialized application
    fails closed with a 503 rather than serving requests with missing data.
    """
    async with factory() as session:
        await seed_from_yaml(session)
        await seed_platform_credentials(session, settings)

    registry = DatabaseModelRegistry(factory)
    pricing = DatabasePricingTable(factory)
    await registry.ensure_loaded()
    await pricing.ensure_loaded()

    encryption_keys = settings.master_encryption_key.get_secret_value()
    resolver = DatabaseCredentialResolver(factory, encryption_keys)
    breaker = InMemoryCircuitBreaker()
    providers = {name: create_provider(name, client) for name in available_providers()}
    router = Router(registry, pricing, breaker)
    executor = Executor(
        providers,
        resolver,
        pricing=pricing,
        breaker=breaker,
        event_sinks=[MetricsObserver()],
        default_timeout_s=settings.default_timeout_s,
    )
    log_service = RequestLogService(factory, store_prompts=settings.store_prompts)
    log_service.start()

    app.state.model_registry = registry
    app.state.pricing_table = pricing
    app.state.credential_resolver = resolver
    app.state.circuit_breaker = breaker
    app.state.providers = providers
    app.state.router = router
    app.state.executor = executor
    app.state.request_log_service = log_service
    app.state.latency_stats = None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Own process-wide resources for the duration of the application."""
    settings: Settings = app.state.settings
    configure_logging(settings.log_level)
    load_builtin_providers()

    limits = httpx.Limits(max_connections=100, max_keepalive_connections=20)
    async with httpx.AsyncClient(limits=limits, timeout=settings.default_timeout_s) as client:
        app.state.http_client = client
        engine = create_engine(settings.database_url)
        app.state.engine = engine
        session_factory = create_session_factory(engine)
        app.state.session_factory = session_factory

        try:
            await _initialize_services(app, settings, client, session_factory)
        except Exception as exc:
            # Startup stays alive so liveness checks keep working; readiness and
            # the service dependencies report the failure instead.
            logger.warning("startup_service_wiring_failed", error=type(exc).__name__)

        try:
            yield
        finally:
            log_service = getattr(app.state, "request_log_service", None)
            if isinstance(log_service, RequestLogService):
                await log_service.stop()
            await engine.dispose()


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
    install_exception_handlers(app)

    @app.get("/health", tags=["ops"])
    async def health() -> dict[str, str]:
        """Liveness probe."""
        return {"status": "ok"}

    app.include_router(readiness_router)
    app.include_router(chat_api.router)
    app.include_router(models_api.router)
    app.include_router(admin_providers.router)
    app.include_router(admin_credentials.router)
    app.include_router(admin_models.router)
    app.include_router(admin_pricing.router)
    app.include_router(admin_api_keys.router)
    app.include_router(admin_usage.router)
    if resolved.metrics_enabled:
        app.include_router(metrics_module.router)

    return app


app = create_app()
