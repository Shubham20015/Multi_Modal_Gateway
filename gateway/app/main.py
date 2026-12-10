"""FastAPI application factory and lifespan wiring."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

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
from app.core.hardening import install_hardening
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
from app.routing.circuit_breaker_redis import RedisCircuitBreaker
from app.routing.latency import RollingLatencyStats
from app.routing.router import Router
from app.services.budget import BudgetManager
from app.services.budget_reconciliation import (
    run_budget_reconciliation_loop,
    stop_budget_reconciliation,
)
from app.services.cache import ResponseCache
from app.services.credentials import DatabaseCredentialResolver, seed_platform_credentials
from app.services.executor import Executor
from app.services.idempotency import IdempotencyStore
from app.services.logging import RequestLogService
from app.services.ratelimit import RateLimiter
from app.services.redis import close_redis, create_redis

API_TITLE = "Multi-Modal LLM Gateway"
API_VERSION = "0.1.0"

logger = get_logger(__name__)


async def _initialize_services(
    app: FastAPI,
    settings: Settings,
    client: httpx.AsyncClient,
    factory: async_sessionmaker[AsyncSession],
    redis: Any | None,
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

    local_breaker = InMemoryCircuitBreaker(
        failure_threshold=settings.circuit_breaker_failure_threshold,
        window_s=settings.circuit_breaker_window_s,
        cooldown_s=settings.circuit_breaker_cooldown_s,
    )
    breaker: Any = local_breaker
    if redis is not None:
        breaker = RedisCircuitBreaker(
            redis,
            prefix=settings.circuit_breaker_key_prefix,
            failure_threshold=settings.circuit_breaker_failure_threshold,
            window_s=settings.circuit_breaker_window_s,
            cooldown_s=settings.circuit_breaker_cooldown_s,
            fallback=local_breaker,
        )

    latency = RollingLatencyStats(window_size=settings.latency_window_size)
    providers = {name: create_provider(name, client) for name in available_providers()}
    # Planning is synchronous, so it uses the in-memory breaker. The Redis
    # breaker keeps that local fallback current; its authoritative shared state
    # is enforced asynchronously by the executor before every attempt.
    router = Router(registry, pricing, local_breaker, latency)
    executor = Executor(
        providers,
        resolver,
        pricing=pricing,
        breaker=breaker,
        latency_stats=latency,
        event_sinks=[MetricsObserver()],
        default_timeout_s=settings.default_timeout_s,
    )
    log_service = RequestLogService(factory, store_prompts=settings.store_prompts)
    log_service.start()

    rate_limiter: RateLimiter | None = None
    if settings.rate_limit_enabled:
        rate_limiter = RateLimiter(
            redis,
            prefix=settings.rate_limit_key_prefix,
            fail_open=settings.rate_limit_fail_open,
        )

    budget_manager: BudgetManager | None = None
    if settings.budget_enabled:
        budget_manager = BudgetManager(
            redis,
            prefix=settings.budget_key_prefix,
            default_daily_usd=settings.budget_daily_usd,
            default_monthly_usd=settings.budget_monthly_usd,
            alert_fraction=settings.budget_alert_fraction,
        )

    idempotency_store: IdempotencyStore | None = None
    if settings.idempotency_enabled:
        idempotency_store = IdempotencyStore(
            redis,
            prefix=settings.idempotency_key_prefix,
            ttl_s=settings.idempotency_ttl_s,
        )

    response_cache: ResponseCache | None = None
    if settings.response_cache_enabled:
        response_cache = ResponseCache(
            redis,
            prefix=settings.response_cache_key_prefix,
            ttl_s=settings.response_cache_ttl_s,
        )

    app.state.model_registry = registry
    app.state.pricing_table = pricing
    app.state.credential_resolver = resolver
    app.state.circuit_breaker = breaker
    app.state.providers = providers
    app.state.router = router
    app.state.executor = executor
    app.state.request_log_service = log_service
    app.state.latency_stats = latency
    app.state.rate_limiter = rate_limiter
    app.state.budget_manager = budget_manager
    app.state.idempotency_store = idempotency_store
    app.state.response_cache = response_cache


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

        redis = await create_redis(settings)
        app.state.redis = redis
        budget_reconciliation_task: asyncio.Task[None] | None = None
        try:
            await _initialize_services(app, settings, client, session_factory, redis)
            budgets = getattr(app.state, "budget_manager", None)
            if budgets is not None and settings.budget_reconciliation_interval_s > 0:
                budget_reconciliation_task = asyncio.create_task(
                    run_budget_reconciliation_loop(
                        session_factory,
                        budgets,
                        settings.budget_reconciliation_interval_s,
                    ),
                    name="budget-reconciliation",
                )
        except Exception as exc:
            # Startup stays alive so liveness checks keep working; readiness and
            # the service dependencies report the failure instead.
            logger.warning("startup_service_wiring_failed", error=type(exc).__name__)

        try:
            yield
        finally:
            await stop_budget_reconciliation(budget_reconciliation_task)
            log_service = getattr(app.state, "request_log_service", None)
            if isinstance(log_service, RequestLogService):
                await log_service.stop()
            await close_redis(redis)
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
    install_hardening(app, resolved)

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
