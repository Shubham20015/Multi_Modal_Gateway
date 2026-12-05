"""In-memory fakes for every service Protocol in ``app.core.interfaces``."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime

from app.core.interfaces import (
    AttemptEvent,
    CircuitState,
    ModelInfo,
    Price,
    Principal,
)
from app.providers.base import Credentials


@dataclass
class FakeModelRegistry:
    """Dictionary-backed ``ModelRegistry`` with alias resolution."""

    models: Sequence[ModelInfo] = field(default_factory=list)
    invalidations: int = 0

    def get(self, model: str) -> ModelInfo:
        for info in self.models:
            if model in (info.id, info.alias):
                return info
        raise KeyError(model)

    def list(self) -> Sequence[ModelInfo]:
        return [info for info in self.models if info.enabled]

    def filter(
        self,
        *,
        capability: str | None = None,
        modality: str | None = None,
        min_context: int | None = None,
        provider: str | None = None,
    ) -> Sequence[ModelInfo]:
        result = self.list()
        if capability is not None:
            result = [info for info in result if info.supports(capability)]
        if modality is not None:
            result = [info for info in result if modality in info.input_modalities]
        if min_context is not None:
            result = [info for info in result if info.context_window >= min_context]
        if provider is not None:
            result = [info for info in result if info.provider == provider]
        return result

    def invalidate(self) -> None:
        self.invalidations += 1


@dataclass
class FakePricingTable:
    """In-memory ``PricingTable`` with ``effective_from`` lookup."""

    prices: dict[str, list[Price]] = field(default_factory=dict)
    invalidations: int = 0

    def add(self, model_id: str, price: Price) -> None:
        self.prices.setdefault(model_id, []).append(price)

    def price_for(self, model_id: str, at: datetime) -> Price | None:
        candidates = [
            price
            for price in self.prices.get(model_id, [])
            if price.effective_from is None or price.effective_from <= at
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda price: price.effective_from or datetime.min)

    def invalidate(self) -> None:
        self.invalidations += 1


@dataclass
class FakeCredentialResolver:
    """Resolver with per-user overrides and a platform fallback."""

    platform: Mapping[str, Credentials] = field(default_factory=dict)
    per_user: Mapping[tuple[str, str], Credentials] = field(default_factory=dict)
    invalidations: list[str | None] = field(default_factory=list)

    async def resolve(self, principal: Principal, provider: str) -> Credentials | None:
        if principal.user_id is not None:
            override = self.per_user.get((principal.user_id, provider))
            if override is not None:
                return override
        return self.platform.get(provider)

    def invalidate(self, provider: str | None = None) -> None:
        self.invalidations.append(provider)


@dataclass
class FakeCircuitBreaker:
    """Breaker whose open set is controlled directly by tests."""

    open_providers: set[str] = field(default_factory=set)
    failures: dict[str, int] = field(default_factory=dict)
    successes: dict[str, int] = field(default_factory=dict)

    def allow(self, provider: str, model: str | None = None) -> bool:
        return provider not in self.open_providers

    def record_success(self, provider: str, model: str | None = None) -> None:
        self.successes[provider] = self.successes.get(provider, 0) + 1
        self.open_providers.discard(provider)

    def record_failure(self, provider: str, model: str | None = None) -> None:
        self.failures[provider] = self.failures.get(provider, 0) + 1

    def state(self, provider: str, model: str | None = None) -> CircuitState:
        return "open" if provider in self.open_providers else "closed"


@dataclass
class FakeLatencyStats:
    """Records latencies and computes percentiles with simple sorting."""

    samples: dict[str, list[float]] = field(default_factory=dict)

    def record(self, model: str, latency_ms: int) -> None:
        self.samples.setdefault(model, []).append(float(latency_ms))

    def _percentile(self, model: str, p: float) -> float | None:
        values = sorted(self.samples.get(model, []))
        if not values:
            return None
        index = min(len(values) - 1, int(round(p * (len(values) - 1))))
        return values[index]

    def p50(self, model: str) -> float | None:
        return self._percentile(model, 0.50)

    def p95(self, model: str) -> float | None:
        return self._percentile(model, 0.95)


@dataclass
class FakeEventSink:
    """Collects executor events for assertions."""

    events: list[AttemptEvent] = field(default_factory=list)
    fallbacks: list[tuple[str, str, str]] = field(default_factory=list)
    completed: list[AttemptEvent] = field(default_factory=list)

    def attempt_started(self, event: AttemptEvent) -> None:
        self.events.append(event)

    def attempt_succeeded(self, event: AttemptEvent) -> None:
        self.events.append(event)

    def attempt_failed(self, event: AttemptEvent) -> None:
        self.events.append(event)

    def attempt_skipped(self, event: AttemptEvent) -> None:
        self.events.append(event)

    def request_completed(self, event: AttemptEvent) -> None:
        self.completed.append(event)

    def fallback_taken(self, request_id: str, from_model: str, to_model: str) -> None:
        self.fallbacks.append((request_id, from_model, to_model))


def model_info(
    model_id: str,
    *,
    provider: str = "fake",
    alias: str | None = None,
    capabilities: Iterable[str] = ("text",),
    modalities: Iterable[str] = ("text",),
    context_window: int = 128_000,
    enabled: bool = True,
    priority: int = 0,
    weight: float = 1.0,
) -> ModelInfo:
    """Convenience builder for test models."""
    return ModelInfo(
        id=model_id,
        alias=alias or model_id,
        provider=provider,
        upstream_name=model_id,
        capabilities=frozenset(capabilities),
        input_modalities=frozenset(modalities),
        context_window=context_window,
        max_output_tokens=4096,
        enabled=enabled,
        priority=priority,
        weight=weight,
    )
