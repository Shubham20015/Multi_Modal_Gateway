"""API tests for POST /v1/chat integration (GW-301)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

import pytest
from fastapi import FastAPI

from app.api.deps import (
    get_budget_manager,
    get_executor,
    get_idempotency_store,
    get_model_registry,
    get_pricing_table,
    get_rate_limiter,
    get_request_log_service,
    get_response_cache,
    get_router,
)
from app.api.deps_auth import get_principal
from app.core.interfaces import Price, Principal
from app.providers.base import Credentials
from app.providers.errors import ContentFilterError, RateLimitError, ServerError
from app.routing.router import Router
from app.services.budget import BudgetDecision
from app.services.cache import ResponseCache
from app.services.executor import Executor
from app.services.idempotency import IdempotencyOutcome
from app.services.logging import RequestLogRecord
from app.services.ratelimit import RateLimitDecision
from tests.fakes.provider import FakeProvider, make_result
from tests.fakes.services import (
    FakeCircuitBreaker,
    FakeCredentialResolver,
    FakeModelRegistry,
    FakePricingTable,
    model_info,
)


@dataclass
class RecordingLogs:
    """Minimal stand-in for ``RequestLogService`` that keeps records."""

    records: list[RequestLogRecord] = field(default_factory=list)

    def enqueue(self, record: RequestLogRecord) -> None:
        self.records.append(record)


@dataclass
class RecordingBudget:
    """Small budget double that makes endpoint settlement observable."""

    allowed: bool = True
    reservations: list[tuple[str, Decimal, Decimal | None]] = field(default_factory=list)
    adjustments: list[tuple[str, Decimal]] = field(default_factory=list)
    releases: list[tuple[str, Decimal]] = field(default_factory=list)

    async def reserve(
        self,
        key_id: str,
        estimate: Decimal,
        *,
        monthly_usd: Decimal | None = None,
    ) -> BudgetDecision:
        self.reservations.append((key_id, estimate, monthly_usd))
        return BudgetDecision(
            allowed=self.allowed,
            reason=None if self.allowed else "budget_exceeded",
        )

    async def adjust(self, key_id: str, delta: Decimal) -> None:
        self.adjustments.append((key_id, delta))

    async def release(self, key_id: str, estimate: Decimal) -> None:
        self.releases.append((key_id, estimate))


@dataclass
class RecordingRateLimiter:
    """Rate limiter double returning one scripted decision."""

    allowed: bool = True
    calls: list[tuple[str, int | None, int | None, int]] = field(default_factory=list)

    async def check(
        self,
        key_id: str,
        *,
        requests_per_minute: int | None,
        tokens_per_minute: int | None,
        estimated_tokens: int = 0,
    ) -> RateLimitDecision:
        self.calls.append((key_id, requests_per_minute, tokens_per_minute, estimated_tokens))
        return RateLimitDecision(
            allowed=self.allowed,
            limit=requests_per_minute,
            remaining=9 if self.allowed else 0,
            reset_after_s=30,
            retry_after_s=None if self.allowed else 12,
            reason=None if self.allowed else "requests",
        )


@dataclass
class MemoryIdempotency:
    """Idempotency store double scoped exactly like the Redis implementation."""

    entries: dict[tuple[str, str], tuple[str, dict[str, Any] | None]] = field(default_factory=dict)

    async def begin(self, key_id: str, idempotency_key: str, body_hash: str) -> IdempotencyOutcome:
        entry = self.entries.get((key_id, idempotency_key))
        if entry is None:
            self.entries[(key_id, idempotency_key)] = (body_hash, None)
            return IdempotencyOutcome(state="new")
        stored_hash, response = entry
        if stored_hash != body_hash:
            return IdempotencyOutcome(state="conflict")
        if response is None:
            return IdempotencyOutcome(state="in_progress")
        return IdempotencyOutcome(state="replay", response=response)

    async def complete(
        self,
        key_id: str,
        idempotency_key: str,
        body_hash: str,
        response: dict[str, Any],
    ) -> None:
        self.entries[(key_id, idempotency_key)] = (body_hash, response)

    async def abandon(self, key_id: str, idempotency_key: str) -> None:
        self.entries.pop((key_id, idempotency_key), None)


@dataclass
class DictRedis:
    """The tiny subset of the Redis client used by ``ResponseCache``."""

    data: dict[str, Any] = field(default_factory=dict)

    async def get(self, key: str) -> Any:
        return self.data.get(key)

    async def set(self, key: str, value: Any, ex: int | None = None) -> None:
        self.data[key] = value


def _price(input_price: str = "0.15", output_price: str = "0.60") -> Price:
    return Price(
        input_per_1m=Decimal(input_price),
        output_per_1m=Decimal(output_price),
    )


def _text_body(model: str = "auto", **routing: Any) -> dict[str, Any]:
    return {
        "model": model,
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}]}],
        "routing": routing,
    }


def _install(
    app: FastAPI,
    *,
    models: list[Any],
    provider: FakeProvider,
    principal: Principal | None = None,
    pricing: FakePricingTable | None = None,
    budget: RecordingBudget | None = None,
    rate_limiter: RecordingRateLimiter | None = None,
    idempotency: MemoryIdempotency | None = None,
    cache: ResponseCache | None = None,
) -> RecordingLogs:
    registry = FakeModelRegistry(models=models)
    table = pricing or FakePricingTable()
    resolver = FakeCredentialResolver(platform={"fake": Credentials(api_key="sk-test")})
    breaker = FakeCircuitBreaker()
    router = Router(registry, table, breaker)
    executor = Executor(
        {"fake": provider},
        resolver,
        pricing=table,
        breaker=breaker,
        max_attempts=1,
        sleep=_noop_sleep,
        jitter=lambda: 0.0,
    )
    logs = RecordingLogs()

    app.dependency_overrides[get_principal] = lambda: principal or Principal(key_id="key-1")
    app.dependency_overrides[get_model_registry] = lambda: registry
    app.dependency_overrides[get_pricing_table] = lambda: table
    app.dependency_overrides[get_router] = lambda: router
    app.dependency_overrides[get_executor] = lambda: executor
    app.dependency_overrides[get_request_log_service] = lambda: logs
    app.dependency_overrides[get_budget_manager] = lambda: budget
    app.dependency_overrides[get_rate_limiter] = lambda: rate_limiter
    app.dependency_overrides[get_idempotency_store] = lambda: idempotency
    app.dependency_overrides[get_response_cache] = lambda: cache
    return logs


async def _noop_sleep(_seconds: float) -> None:
    await asyncio.sleep(0)


async def test_happy_path_headers_and_logging(app: FastAPI, client: Any) -> None:
    pricing = FakePricingTable()
    pricing.add("cheap", _price())
    pricing.add("pricey", _price("1.00", "2.00"))
    provider = FakeProvider(results=[make_result("hello", input_tokens=10, output_tokens=5)])
    logs = _install(
        app,
        models=[
            model_info("pricey", provider="fake"),
            model_info("cheap", provider="fake"),
        ],
        provider=provider,
        pricing=pricing,
    )

    response = await client.post("/v1/chat", json=_text_body(strategy="cheapest"))

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["model_used"] == "cheap"
    assert body["output"][0]["text"] == "hello"
    assert response.headers["X-Model-Used"] == "cheap"
    assert response.headers["X-Request-ID"]
    assert Decimal(response.headers["X-Gateway-Cost-USD"]) == Decimal(
        str(body["cost"]["total_usd"])
    )
    assert provider.calls[0][1] == "cheap"
    assert len(logs.records) == 1
    assert logs.records[0].model_used == "cheap"
    assert logs.records[0].request_id == response.headers["X-Request-ID"]


async def test_budget_is_reserved_then_settled_with_actual_cost(app: FastAPI, client: Any) -> None:
    pricing = FakePricingTable()
    pricing.add("only", _price())
    provider = FakeProvider(results=[make_result("hello", input_tokens=10, output_tokens=5)])
    budget = RecordingBudget()
    _install(
        app,
        models=[model_info("only", provider="fake")],
        provider=provider,
        pricing=pricing,
        principal=Principal(key_id="key-1", budget_usd=Decimal("1.00")),
        budget=budget,
    )

    response = await client.post("/v1/chat", json=_text_body("only"))

    assert response.status_code == 200, response.text
    assert len(budget.reservations) == 1
    assert budget.reservations[0][2] == Decimal("1.00")
    assert len(budget.adjustments) == 1


async def test_budget_exceeded_blocks_provider_call(app: FastAPI, client: Any) -> None:
    pricing = FakePricingTable()
    pricing.add("only", _price())
    provider = FakeProvider(results=[make_result()])
    budget = RecordingBudget(allowed=False)
    _install(
        app,
        models=[model_info("only", provider="fake")],
        provider=provider,
        pricing=pricing,
        budget=budget,
    )

    response = await client.post("/v1/chat", json=_text_body("only"))

    assert response.status_code == 429
    assert response.json()["code"] == "budget_exceeded"
    assert provider.calls == []


async def test_rate_limit_denial_returns_429_with_headers_and_skips_provider(
    app: FastAPI, client: Any
) -> None:
    pricing = FakePricingTable()
    pricing.add("only", _price())
    provider = FakeProvider(results=[make_result()])
    limiter = RecordingRateLimiter(allowed=False)
    _install(
        app,
        models=[model_info("only", provider="fake")],
        provider=provider,
        pricing=pricing,
        principal=Principal(key_id="key-1", requests_per_minute=10, tokens_per_minute=100),
        rate_limiter=limiter,
    )

    response = await client.post("/v1/chat", json=_text_body("only"))

    assert response.status_code == 429
    assert response.json()["code"] == "rate_limited"
    assert response.headers["X-RateLimit-Limit"] == "10"
    assert response.headers["X-RateLimit-Remaining"] == "0"
    assert response.headers["Retry-After"] == "12"
    assert provider.calls == []


async def test_rate_limit_headers_are_attached_to_success(app: FastAPI, client: Any) -> None:
    pricing = FakePricingTable()
    pricing.add("only", _price())
    provider = FakeProvider(results=[make_result()])
    _install(
        app,
        models=[model_info("only", provider="fake")],
        provider=provider,
        pricing=pricing,
        principal=Principal(key_id="key-1", requests_per_minute=10, tokens_per_minute=100),
        rate_limiter=RecordingRateLimiter(),
    )

    response = await client.post("/v1/chat", json=_text_body("only"))

    assert response.status_code == 200, response.text
    assert response.headers["X-RateLimit-Limit"] == "10"
    assert response.headers["X-RateLimit-Remaining"] == "9"


async def test_idempotency_replay_skips_the_provider(app: FastAPI, client: Any) -> None:
    pricing = FakePricingTable()
    pricing.add("only", _price())
    provider = FakeProvider(results=[make_result("hello")])
    _install(
        app,
        models=[model_info("only", provider="fake")],
        provider=provider,
        pricing=pricing,
        idempotency=MemoryIdempotency(),
    )
    body = _text_body("only")
    headers = {"Idempotency-Key": "retry-me"}

    first = await client.post("/v1/chat", json=body, headers=headers)
    second = await client.post("/v1/chat", json=body, headers=headers)

    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    assert second.json() == first.json()
    assert second.headers["X-Idempotency-Replayed"] == "true"
    assert len(provider.calls) == 1

    conflicting = await client.post(
        "/v1/chat",
        json=_text_body("auto"),
        headers=headers,
    )
    assert conflicting.status_code == 409
    assert conflicting.json()["code"] == "idempotency_conflict"


async def test_cache_hit_is_marked_and_free(app: FastAPI, client: Any) -> None:
    pricing = FakePricingTable()
    pricing.add("only", _price())
    provider = FakeProvider(results=[make_result("hello")])
    _install(
        app,
        models=[model_info("only", provider="fake")],
        provider=provider,
        pricing=pricing,
        cache=ResponseCache(DictRedis(), ttl_s=60),
    )
    body = _text_body("only")
    body["params"] = {"temperature": 0}

    first = await client.post("/v1/chat", json=body)
    second = await client.post("/v1/chat", json=body)

    assert first.status_code == 200, first.text
    assert second.status_code == 200, second.text
    assert second.headers["X-Gateway-Cached"] == "true"
    assert second.json()["cached"] is True
    assert Decimal(str(second.json()["cost"]["total_usd"])) == Decimal("0")
    assert len(provider.calls) == 1


async def test_unknown_model_returns_404(app: FastAPI, client: Any) -> None:
    provider = FakeProvider(results=[make_result()])
    _install(app, models=[model_info("known", provider="fake")], provider=provider)

    response = await client.post("/v1/chat", json=_text_body("missing"))

    assert response.status_code == 404
    body = response.json()
    assert body["code"] == "unknown_model"
    assert body["request_id"] == response.headers["X-Request-ID"]
    assert provider.calls == []


async def test_no_eligible_model_returns_422_with_reasons(app: FastAPI, client: Any) -> None:
    provider = FakeProvider(results=[make_result()])
    _install(app, models=[model_info("text-only", provider="fake")], provider=provider)
    body = {
        "model": "auto",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe"},
                    {"type": "image_url", "url": "https://example.test/cat.png"},
                ],
            }
        ],
    }

    response = await client.post("/v1/chat", json=body)

    assert response.status_code == 422
    payload = response.json()
    assert payload["code"] == "no_eligible_model"
    assert "missing modality: image" in payload["message"]
    assert provider.calls == []


async def test_vision_request_skips_text_only_model(app: FastAPI, client: Any) -> None:
    provider = FakeProvider(results=[make_result("a cat")])
    _install(
        app,
        models=[
            model_info("text-only", provider="fake", modalities=("text",)),
            model_info("vision", provider="fake", modalities=("text", "image")),
        ],
        provider=provider,
    )
    body = {
        "model": "auto",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe"},
                    {"type": "image_url", "url": "https://example.test/cat.png"},
                ],
            }
        ],
    }

    response = await client.post("/v1/chat", json=body)

    assert response.status_code == 200, response.text
    assert response.json()["model_used"] == "vision"
    assert provider.calls[0][1] == "vision"


async def test_explicit_model_falls_back_on_failure(app: FastAPI, client: Any) -> None:
    provider = FakeProvider(
        results=[ServerError("upstream exploded", provider="fake"), make_result("backup ok")]
    )
    _install(
        app,
        models=[
            model_info("primary", provider="fake"),
            model_info("backup", provider="fake"),
        ],
        provider=provider,
    )
    body = _text_body("primary", strategy="explicit", fallbacks=["backup"])

    response = await client.post("/v1/chat", json=body)

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["model_used"] == "backup"
    assert [attempt["status"] for attempt in payload["fallback_trace"]] == ["failed", "success"]
    assert [call[1] for call in provider.calls] == ["primary", "backup"]


async def test_all_candidates_failed_returns_502_with_trace(app: FastAPI, client: Any) -> None:
    provider = FakeProvider(results=[ServerError("boom", provider="fake")])
    logs = _install(app, models=[model_info("only", provider="fake")], provider=provider)

    response = await client.post("/v1/chat", json=_text_body("only"))

    assert response.status_code == 502
    payload = response.json()
    assert payload["code"] == "all_candidates_failed"
    assert payload["fallback_trace"][0]["status"] == "failed"
    assert "boom" not in response.text
    assert logs.records[0].error_code == "all_candidates_failed"


async def test_provider_rate_limit_maps_to_429(app: FastAPI, client: Any) -> None:
    provider = FakeProvider(results=[RateLimitError("slow down", provider="fake", retry_after=2.0)])
    _install(app, models=[model_info("only", provider="fake")], provider=provider)

    response = await client.post("/v1/chat", json=_text_body("only"))

    assert response.status_code == 429
    assert response.json()["code"] == "rate_limited"
    assert response.headers["Retry-After"] == "2"


async def test_deadline_maps_to_504(app: FastAPI, client: Any) -> None:
    provider = FakeProvider(results=[TimeoutError()])
    _install(app, models=[model_info("only", provider="fake")], provider=provider)
    body = _text_body("only")
    body["routing"] = {"strategy": "explicit", "timeout_s": 5}

    response = await client.post("/v1/chat", json=body)

    assert response.status_code == 504
    assert response.json()["code"] == "deadline_exceeded"


async def test_content_filter_maps_to_400(app: FastAPI, client: Any) -> None:
    provider = FakeProvider(results=[ContentFilterError("blocked", provider="fake")])
    _install(app, models=[model_info("only", provider="fake")], provider=provider)

    response = await client.post("/v1/chat", json=_text_body("only"))

    assert response.status_code == 400
    assert response.json()["code"] == "content_filtered"


async def test_validation_error_uses_unified_envelope(app: FastAPI, client: Any) -> None:
    provider = FakeProvider(results=[make_result()])
    _install(app, models=[model_info("only", provider="fake")], provider=provider)

    response = await client.post("/v1/chat", json={"model": "only", "messages": []})

    assert response.status_code == 422
    payload = response.json()
    assert payload["code"] == "validation_error"
    assert payload["request_id"] == response.headers["X-Request-ID"]
    assert "messages" in payload["message"]


@pytest.mark.parametrize("strategy", ["explicit", "priority"])
async def test_routing_strategies_are_accepted(app: FastAPI, client: Any, strategy: str) -> None:
    provider = FakeProvider(results=[make_result()])
    _install(
        app,
        models=[model_info("one", provider="fake"), model_info("two", provider="fake")],
        provider=provider,
    )

    response = await client.post("/v1/chat", json=_text_body(strategy=strategy))

    assert response.status_code == 200
