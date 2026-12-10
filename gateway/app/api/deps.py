"""FastAPI dependencies for the gateway services.

The application lifespan owns the long-lived service objects and stores them on
``app.state``. Tests replace them with fakes either by setting state directly
or by overriding these dependency functions.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any, cast

import httpx
from fastapi import Depends, HTTPException, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps_auth import get_principal, require_admin, require_user
from app.core.config import Settings, get_settings
from app.core.interfaces import (
    CircuitBreaker,
    CredentialResolver,
    LatencyStats,
    ModelRegistry,
    PricingTable,
    Principal,
)
from app.db.session import get_session
from app.providers.base import LLMProvider
from app.routing.router import Router
from app.services.budget import BudgetManager
from app.services.cache import ResponseCache
from app.services.executor import Executor
from app.services.idempotency import IdempotencyStore
from app.services.logging import RequestLogService
from app.services.ratelimit import RateLimiter

__all__ = [
    "AdminDep",
    "AdminPrincipalDep",
    "BudgetManagerDep",
    "CircuitBreakerDep",
    "CredentialResolverDep",
    "ExecutorDep",
    "HttpClientDep",
    "IdempotencyStoreDep",
    "LatencyStatsDep",
    "ModelRegistryDep",
    "PricingTableDep",
    "PrincipalDep",
    "ProvidersDep",
    "RateLimiterDep",
    "RequestLogServiceDep",
    "ResponseCacheDep",
    "RouterDep",
    "SessionDep",
    "SettingsDep",
    "get_budget_manager",
    "get_circuit_breaker",
    "get_credential_resolver",
    "get_executor",
    "get_http_client",
    "get_idempotency_store",
    "get_latency_stats",
    "get_model_registry",
    "get_pricing_table",
    "get_providers",
    "get_rate_limiter",
    "get_request_log_service",
    "get_response_cache",
    "get_router",
]


def _state(request: Request, name: str) -> Any:
    value: Any = getattr(request.app.state, name, None)
    if value is None:
        raise HTTPException(
            status_code=503,
            detail={"code": "service_unavailable", "message": f"{name} is not initialized"},
        )
    return value


def get_model_registry(request: Request) -> ModelRegistry:
    """Return the initialized model registry."""
    return cast(ModelRegistry, _state(request, "model_registry"))


def get_pricing_table(request: Request) -> PricingTable:
    """Return the initialized pricing table."""
    return cast(PricingTable, _state(request, "pricing_table"))


def get_credential_resolver(request: Request) -> CredentialResolver:
    """Return the initialized credential resolver."""
    return cast(CredentialResolver, _state(request, "credential_resolver"))


def get_circuit_breaker(request: Request) -> CircuitBreaker:
    """Return the initialized circuit breaker."""
    return cast(CircuitBreaker, _state(request, "circuit_breaker"))


def get_latency_stats(request: Request) -> LatencyStats | None:
    """Return optional rolling latency statistics."""
    return cast(LatencyStats | None, getattr(request.app.state, "latency_stats", None))


def get_providers(request: Request) -> Mapping[str, LLMProvider]:
    """Return the provider-name to adapter mapping."""
    return cast(Mapping[str, LLMProvider], _state(request, "providers"))


def get_router(request: Request) -> Router:
    """Return the initialized router."""
    return cast(Router, _state(request, "router"))


def get_executor(request: Request) -> Executor:
    """Return the initialized executor."""
    return cast(Executor, _state(request, "executor"))


def get_request_log_service(request: Request) -> RequestLogService:
    """Return the initialized request-log service."""
    return cast(RequestLogService, _state(request, "request_log_service"))


def get_http_client(request: Request) -> httpx.AsyncClient:
    """Return the shared upstream HTTP client."""
    return cast(httpx.AsyncClient, _state(request, "http_client"))


def get_rate_limiter(request: Request) -> RateLimiter | None:
    """Return the optional per-key rate limiter."""
    return cast(RateLimiter | None, getattr(request.app.state, "rate_limiter", None))


def get_budget_manager(request: Request) -> BudgetManager | None:
    """Return the optional per-key budget manager."""
    return cast(BudgetManager | None, getattr(request.app.state, "budget_manager", None))


def get_idempotency_store(request: Request) -> IdempotencyStore | None:
    """Return the optional idempotency store."""
    return cast(
        IdempotencyStore | None,
        getattr(request.app.state, "idempotency_store", None),
    )


def get_response_cache(request: Request) -> ResponseCache | None:
    """Return the optional exact-match response cache."""
    return cast(ResponseCache | None, getattr(request.app.state, "response_cache", None))


SettingsDep = Annotated[Settings, Depends(get_settings)]
SessionDep = Annotated[AsyncSession, Depends(get_session)]
PrincipalDep = Annotated[Principal, Depends(require_user)]
AdminDep = Annotated[Principal, Depends(require_admin)]
AdminPrincipalDep = Annotated[Principal, Depends(get_principal)]
ModelRegistryDep = Annotated[ModelRegistry, Depends(get_model_registry)]
PricingTableDep = Annotated[PricingTable, Depends(get_pricing_table)]
CredentialResolverDep = Annotated[CredentialResolver, Depends(get_credential_resolver)]
CircuitBreakerDep = Annotated[CircuitBreaker, Depends(get_circuit_breaker)]
ProvidersDep = Annotated[Mapping[str, LLMProvider], Depends(get_providers)]
RouterDep = Annotated[Router, Depends(get_router)]
ExecutorDep = Annotated[Executor, Depends(get_executor)]
RequestLogServiceDep = Annotated[RequestLogService, Depends(get_request_log_service)]
HttpClientDep = Annotated[httpx.AsyncClient, Depends(get_http_client)]
LatencyStatsDep = Annotated[LatencyStats | None, Depends(get_latency_stats)]
RateLimiterDep = Annotated[RateLimiter | None, Depends(get_rate_limiter)]
BudgetManagerDep = Annotated[BudgetManager | None, Depends(get_budget_manager)]
IdempotencyStoreDep = Annotated[IdempotencyStore | None, Depends(get_idempotency_store)]
ResponseCacheDep = Annotated[ResponseCache | None, Depends(get_response_cache)]
