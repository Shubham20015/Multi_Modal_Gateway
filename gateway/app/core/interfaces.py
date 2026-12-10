"""Service contracts shared by routing, execution and observability.

These Protocols are the seams between stories. Implementations live in their
own modules (static registry, DB repositories, in-memory and Redis breakers,
observers) and tests provide fakes from :mod:`tests.fakes`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Literal, Protocol, runtime_checkable

from app.providers.base import Credentials
from app.schemas import Usage

Role = Literal["admin", "user"]
CircuitState = Literal["closed", "open", "half_open"]


@dataclass(frozen=True)
class ModelInfo:
    """A routable model and its capabilities."""

    id: str
    alias: str
    provider: str
    upstream_name: str
    capabilities: frozenset[str] = field(default_factory=frozenset)
    input_modalities: frozenset[str] = field(default_factory=lambda: frozenset({"text"}))
    context_window: int = 0
    max_output_tokens: int = 0
    enabled: bool = True
    priority: int = 0
    weight: float = 1.0

    def supports(self, capability: str) -> bool:
        """Return whether the model declares ``capability``."""
        return capability in self.capabilities


@dataclass(frozen=True)
class Price:
    """Token and modality prices, in USD per 1M tokens unless stated."""

    input_per_1m: Decimal
    output_per_1m: Decimal
    cached_input_per_1m: Decimal | None = None
    per_image_usd: Decimal | None = None
    per_audio_second_usd: Decimal | None = None
    effective_from: datetime | None = None


@dataclass(frozen=True)
class Principal:
    """The authenticated caller of the gateway API."""

    key_id: str
    role: Role = "user"
    user_id: str | None = None
    org_id: str | None = None
    allowed_models: frozenset[str] | None = None
    requests_per_minute: int | None = None
    tokens_per_minute: int | None = None
    budget_usd: Decimal | None = None


@dataclass(frozen=True)
class AttemptEvent:
    """An executor event consumed by metrics and request logging."""

    request_id: str
    model: str
    provider: str
    status: Literal["started", "succeeded", "failed", "skipped"]
    latency_ms: int | None = None
    error_code: str | None = None
    attempt_index: int = 0
    provider_response_id: str | None = None
    usage: Usage | None = None
    cost_usd: Decimal | None = None


@runtime_checkable
class ModelRegistry(Protocol):
    """Look up models and filter them by capability or modality."""

    def get(self, model: str) -> ModelInfo:
        """Resolve an id or alias; raise ``KeyError`` when unknown."""

    def list(self) -> Sequence[ModelInfo]:
        """Return all enabled models."""

    def filter(
        self,
        *,
        capability: str | None = None,
        modality: str | None = None,
        min_context: int | None = None,
        provider: str | None = None,
    ) -> Sequence[ModelInfo]:
        """Return enabled models matching every provided constraint."""

    def invalidate(self) -> None:
        """Drop cached registry data after an admin change."""


@runtime_checkable
class PricingTable(Protocol):
    """Resolve the price in effect for a model at a point in time."""

    def price_for(self, model_id: str, at: datetime) -> Price | None:
        """Return the latest price whose ``effective_from`` is not after ``at``."""

    def invalidate(self) -> None:
        """Drop cached pricing data after an admin change."""


@runtime_checkable
class CredentialResolver(Protocol):
    """Resolve credentials with user > org > platform precedence."""

    async def resolve(self, principal: Principal, provider: str) -> Credentials | None:
        """Return credentials, or ``None`` when no usable key exists."""

    def invalidate(self, provider: str | None = None) -> None:
        """Drop cached credentials after an admin change."""


@runtime_checkable
class CircuitBreaker(Protocol):
    """Per-provider (optionally per-model) circuit breaker."""

    def allow(self, provider: str, model: str | None = None) -> bool:
        """Return ``True`` when a request may be attempted."""

    def record_success(self, provider: str, model: str | None = None) -> None:
        """Record a healthy call."""

    def record_failure(self, provider: str, model: str | None = None) -> None:
        """Record an unhealthy call."""

    def state(self, provider: str, model: str | None = None) -> CircuitState:
        """Return ``closed``, ``open`` or ``half_open``."""


@runtime_checkable
class LatencyStats(Protocol):
    """Rolling latency statistics used by the lowest-latency strategy."""

    def record(self, model: str, latency_ms: int) -> None:
        """Record one observed latency."""

    def p50(self, model: str) -> float | None:
        """Return the rolling median, or ``None`` without data."""

    def p95(self, model: str) -> float | None:
        """Return the rolling 95th percentile, or ``None`` without data."""


@runtime_checkable
class EventSink(Protocol):
    """Receives executor events without coupling the executor to metrics."""

    def attempt_started(self, event: AttemptEvent) -> None:
        """An upstream attempt is about to start."""

    def attempt_succeeded(self, event: AttemptEvent) -> None:
        """An upstream attempt succeeded."""

    def attempt_failed(self, event: AttemptEvent) -> None:
        """An upstream attempt failed."""

    def attempt_skipped(self, event: AttemptEvent) -> None:
        """A candidate was skipped before an upstream call."""

    def request_completed(self, event: AttemptEvent) -> None:
        """Final outcome for the request, emitted once per request."""

    def fallback_taken(self, request_id: str, from_model: str, to_model: str) -> None:
        """The executor moved to the next candidate."""
