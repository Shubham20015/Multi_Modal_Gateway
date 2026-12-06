"""API tests for POST /v1/chat integration (GW-301)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

import pytest
from fastapi import FastAPI

from app.api.deps import (
    get_executor,
    get_model_registry,
    get_pricing_table,
    get_request_log_service,
    get_router,
)
from app.api.deps_auth import get_principal
from app.core.interfaces import Price, Principal
from app.providers.base import Credentials
from app.providers.errors import ContentFilterError, RateLimitError, ServerError
from app.routing.router import Router
from app.services.executor import Executor
from app.services.logging import RequestLogRecord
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
