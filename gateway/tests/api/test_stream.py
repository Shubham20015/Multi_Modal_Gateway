"""API tests for streaming chat completions over SSE (GW-401)."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

import pytest
from fastapi import FastAPI

from app.api.chat_stream import stream_frames
from app.api.deps import (
    get_budget_manager,
    get_executor,
    get_model_registry,
    get_pricing_table,
    get_rate_limiter,
    get_request_log_service,
    get_router,
)
from app.api.deps_auth import get_principal
from app.core.interfaces import Price, Principal
from app.providers.base import Credentials
from app.providers.errors import ServerError
from app.routing.router import Router
from app.routing.strategies import Candidate
from app.schemas import StreamChunk, TextPart, UnifiedRequest, Usage
from app.services.budget import BudgetDecision
from app.services.cost import calculate_cost
from app.services.executor import Executor
from app.services.logging import RequestLogRecord
from app.services.ratelimit import RateLimitDecision
from tests.fakes.provider import FakeProvider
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
    """Budget double that records reservations and settlements."""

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
    """Rate limiter double with one scripted decision."""

    allowed: bool = True

    async def check(
        self,
        key_id: str,
        *,
        requests_per_minute: int | None,
        tokens_per_minute: int | None,
        estimated_tokens: int = 0,
    ) -> RateLimitDecision:
        return RateLimitDecision(
            allowed=self.allowed,
            limit=requests_per_minute,
            remaining=9 if self.allowed else 0,
            reset_after_s=30,
            retry_after_s=None if self.allowed else 12,
            reason=None if self.allowed else "requests",
        )


def _price(input_price: str = "0.15", output_price: str = "0.60") -> Price:
    return Price(
        input_per_1m=Decimal(input_price),
        output_per_1m=Decimal(output_price),
    )


def _stream_body(model: str = "auto", **routing: Any) -> dict[str, Any]:
    return {
        "model": model,
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}]}],
        "routing": routing,
        "stream": True,
    }


def _chunk(
    text: str = "",
    *,
    model: str = "fake-model",
    finish_reason: str | None = None,
    usage: Usage | None = None,
) -> StreamChunk:
    return StreamChunk(
        id="stream-1",
        model_used=model,
        provider="fake",
        delta=[TextPart(text=text)] if text else [],
        finish_reason=finish_reason,
        usage=usage,
    )


def _install(
    app: FastAPI,
    *,
    models: list[Any],
    provider: FakeProvider,
    pricing: FakePricingTable | None = None,
    principal: Principal | None = None,
    budget: RecordingBudget | None = None,
    rate_limiter: RecordingRateLimiter | None = None,
) -> tuple[RecordingLogs, Executor]:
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
    return logs, executor


async def _noop_sleep(_seconds: float) -> None:
    await asyncio.sleep(0)


def _events(body: str) -> list[tuple[str, str]]:
    """Parse SSE frames, ignoring heartbeat comments."""
    events: list[tuple[str, str]] = []
    event: str | None = None
    data: list[str] = []
    for line in body.splitlines():
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            event = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            data.append(line.split(":", 1)[1].strip())
        elif not line:
            if data:
                events.append((event or "message", "\n".join(data)))
            event, data = None, []
    if data:
        events.append((event or "message", "\n".join(data)))
    return events


def _named(events: list[tuple[str, str]], name: str) -> list[dict[str, Any]]:
    return [json.loads(data) for event, data in events if event == name]


async def test_stream_completes_with_usage_cost_and_single_log(app: FastAPI, client: Any) -> None:
    pricing = FakePricingTable()
    price = _price()
    pricing.add("cheap", price)
    usage = Usage(input_tokens=10, output_tokens=5)
    provider = FakeProvider(
        stream_scripts=[
            [
                _chunk("hel", model="cheap"),
                _chunk("lo", model="cheap"),
                _chunk(model="cheap", finish_reason="stop", usage=usage),
            ]
        ]
    )
    logs, _ = _install(
        app,
        models=[model_info("cheap", provider="fake")],
        provider=provider,
        pricing=pricing,
    )

    response = await client.post("/v1/chat", json=_stream_body("cheap"))

    assert response.status_code == 200, response.text
    assert response.headers["content-type"].startswith("text/event-stream")
    events = _events(response.text)
    chunks = _named(events, "chunk")
    done = _named(events, "done")

    assert [part["text"] for event in chunks for part in event["delta"]] == ["hel", "lo"]
    assert len(done) == 1
    final = done[0]
    assert final["usage"] == usage.model_dump(mode="json")
    assert final["model_used"] == "cheap"
    assert final["provider"] == "fake"
    assert final["finish_reason"] == "stop"
    assert final["fallback_trace"][-1]["status"] == "success"
    assert Decimal(str(final["cost"]["total_usd"])) == calculate_cost(usage, price).total_usd
    assert events[-1] == ("message", "[DONE]")

    assert len(logs.records) == 1
    record = logs.records[0]
    assert record.status == "success"
    assert record.error_code is None
    assert record.model_used == "cheap"
    assert record.provider == "fake"
    assert (record.input_tokens, record.output_tokens) == (10, 5)
    assert record.cost_usd == calculate_cost(usage, price).total_usd
    assert record.request_id == response.headers["X-Request-ID"]
    assert provider.stream_calls[0][1] == "cheap"


async def test_unknown_model_with_stream_returns_json_404(app: FastAPI, client: Any) -> None:
    provider = FakeProvider(stream_scripts=[[_chunk("ignored")]])
    logs, _ = _install(app, models=[model_info("known", provider="fake")], provider=provider)

    response = await client.post("/v1/chat", json=_stream_body("missing"))

    assert response.status_code == 404
    assert "text/event-stream" not in response.headers["content-type"]
    assert response.json()["code"] == "unknown_model"
    assert provider.stream_calls == []
    assert len(logs.records) == 1
    assert logs.records[0].error_code == "unknown_model"


async def test_no_eligible_model_with_stream_returns_json_422(app: FastAPI, client: Any) -> None:
    provider = FakeProvider(stream_scripts=[[_chunk("ignored")]])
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
        "stream": True,
    }

    response = await client.post("/v1/chat", json=body)

    assert response.status_code == 422
    assert "text/event-stream" not in response.headers["content-type"]
    assert response.json()["code"] == "no_eligible_model"
    assert provider.stream_calls == []


async def test_mid_stream_failure_emits_error_without_fallback(app: FastAPI, client: Any) -> None:
    provider = FakeProvider(
        stream_scripts=[
            [_chunk("partial", model="primary"), ServerError("boom", provider="fake")],
            [_chunk("backup", model="backup")],
        ]
    )
    logs, _ = _install(
        app,
        models=[
            model_info("primary", provider="fake"),
            model_info("backup", provider="fake"),
        ],
        provider=provider,
    )
    body = _stream_body("primary", strategy="explicit", fallbacks=["backup"])

    response = await client.post("/v1/chat", json=body)

    assert response.status_code == 200, response.text
    events = _events(response.text)
    errors = _named(events, "error")

    assert len(errors) == 1
    assert errors[0]["code"] == "provider_error"
    assert "boom" not in response.text
    assert _named(events, "done") == []
    assert [call[1] for call in provider.stream_calls] == ["primary"]
    assert len(logs.records) == 1
    assert logs.records[0].error_code == "provider_error"


async def test_fallback_before_first_byte_succeeds_on_backup(app: FastAPI, client: Any) -> None:
    provider = FakeProvider(
        stream_scripts=[
            [ServerError("boom", provider="fake")],
            [_chunk("backup ok", model="backup")],
        ]
    )
    logs, _ = _install(
        app,
        models=[
            model_info("primary", provider="fake"),
            model_info("backup", provider="fake"),
        ],
        provider=provider,
    )
    body = _stream_body("primary", strategy="explicit", fallbacks=["backup"])

    response = await client.post("/v1/chat", json=body)

    assert response.status_code == 200, response.text
    events = _events(response.text)
    assert _named(events, "error") == []
    done = _named(events, "done")
    assert len(done) == 1
    assert done[0]["model_used"] == "backup"
    assert [attempt["status"] for attempt in done[0]["fallback_trace"]] == ["failed", "success"]
    assert [call[1] for call in provider.stream_calls] == ["primary", "backup"]
    assert len(logs.records) == 1
    assert logs.records[0].status == "success"
    assert logs.records[0].model_used == "backup"


class BlockingProvider(FakeProvider):
    """Yields one chunk, then blocks until the stream is cancelled."""

    def __init__(self) -> None:
        super().__init__()
        self.blocked = asyncio.Event()
        self.cleaned = asyncio.Event()

    async def stream(
        self,
        req: UnifiedRequest,
        creds: Credentials,
        model: str,
    ):
        self.stream_calls.append((req, model, creds))
        try:
            yield _chunk("hi", model=model)
            self.blocked.set()
            await asyncio.Event().wait()
        finally:
            self.cleaned.set()


async def test_client_disconnect_cancels_upstream_and_logs_estimate() -> None:
    provider = BlockingProvider()
    price = _price()
    table = FakePricingTable()
    table.add("only", price)
    executor = Executor(
        {"fake": provider},
        FakeCredentialResolver(platform={"fake": Credentials(api_key="sk-test")}),
        pricing=table,
        max_attempts=1,
    )
    logs = RecordingLogs()
    request = UnifiedRequest(
        model="only",
        messages=[{"role": "user", "content": [{"type": "text", "text": "hello"}]}],
        stream=True,
        request_id="req-stream",
    )
    candidates = [
        Candidate(model=model_info("only", provider="fake"), provider="fake", price=price)
    ]
    frames = stream_frames(
        request=request,
        request_id="req-stream",
        candidates=candidates,
        principal=Principal(key_id="key-1"),
        executor=executor,
        logs=logs,
        api_key_id=None,
        heartbeat_s=5.0,
    )

    first = await anext(frames)
    assert first.startswith("event: chunk")

    pending = asyncio.create_task(anext(frames))
    await asyncio.wait_for(provider.blocked.wait(), timeout=1.0)
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    await frames.aclose()

    assert provider.cleaned.is_set()
    assert len(logs.records) == 1
    record = logs.records[0]
    assert record.status == "success"
    assert record.error_code == "client_disconnect_estimated"
    assert record.cost_usd > 0


class SlowProvider(FakeProvider):
    """Yields a chunk, pauses, then finishes, so heartbeats can interleave."""

    async def stream(
        self,
        req: UnifiedRequest,
        creds: Credentials,
        model: str,
    ):
        self.stream_calls.append((req, model, creds))
        yield _chunk("slow", model=model)
        await asyncio.sleep(0.05)
        yield _chunk(
            model=model,
            finish_reason="stop",
            usage=Usage(input_tokens=2, output_tokens=1),
        )


async def test_heartbeat_comments_keep_idle_stream_alive() -> None:
    provider = SlowProvider()
    executor = Executor(
        {"fake": provider},
        FakeCredentialResolver(platform={"fake": Credentials(api_key="sk-test")}),
        max_attempts=1,
    )
    logs = RecordingLogs()
    request = UnifiedRequest(
        model="only",
        messages=[{"role": "user", "content": [{"type": "text", "text": "hello"}]}],
        stream=True,
        request_id="req-heartbeat",
    )
    candidates = [Candidate(model=model_info("only", provider="fake"), provider="fake")]
    frames = stream_frames(
        request=request,
        request_id="req-heartbeat",
        candidates=candidates,
        principal=Principal(key_id="key-1"),
        executor=executor,
        logs=logs,
        api_key_id=None,
        heartbeat_s=0.01,
    )

    body = "".join([frame async for frame in frames])

    assert ": keep-alive\n\n" in body
    assert _named(_events(body), "done")
    assert len(logs.records) == 1


async def test_stream_budget_denial_returns_json_429(app: FastAPI, client: Any) -> None:
    pricing = FakePricingTable()
    pricing.add("only", _price())
    provider = FakeProvider(stream_scripts=[[_chunk("unused")]])
    budget = RecordingBudget(allowed=False)
    _install(
        app,
        models=[model_info("only", provider="fake")],
        provider=provider,
        pricing=pricing,
        budget=budget,
    )

    response = await client.post("/v1/chat", json=_stream_body("only"))

    assert response.status_code == 429
    assert response.json()["code"] == "budget_exceeded"
    assert provider.stream_calls == []
    assert len(budget.reservations) == 1


async def test_stream_reserves_then_settles_the_budget(app: FastAPI, client: Any) -> None:
    pricing = FakePricingTable()
    pricing.add("only", _price())
    provider = FakeProvider(
        stream_scripts=[
            [
                _chunk("hello", model="only"),
                _chunk(
                    model="only",
                    finish_reason="stop",
                    usage=Usage(input_tokens=10, output_tokens=5),
                ),
            ]
        ]
    )
    budget = RecordingBudget()
    _install(
        app,
        models=[model_info("only", provider="fake")],
        provider=provider,
        pricing=pricing,
        budget=budget,
    )

    response = await client.post("/v1/chat", json=_stream_body("only"))

    assert response.status_code == 200, response.text
    assert len(budget.reservations) == 1
    assert len(budget.adjustments) == 1
    assert budget.releases == []


async def test_stream_forwards_rate_limit_headers(app: FastAPI, client: Any) -> None:
    pricing = FakePricingTable()
    pricing.add("only", _price())
    provider = FakeProvider(
        stream_scripts=[
            [
                _chunk(
                    model="only", finish_reason="stop", usage=Usage(input_tokens=1, output_tokens=1)
                )
            ]
        ]
    )
    _install(
        app,
        models=[model_info("only", provider="fake")],
        provider=provider,
        pricing=pricing,
        principal=Principal(key_id="key-1", requests_per_minute=10, tokens_per_minute=100),
        rate_limiter=RecordingRateLimiter(),
    )

    response = await client.post("/v1/chat", json=_stream_body("only"))

    assert response.status_code == 200, response.text
    assert response.headers["X-RateLimit-Limit"] == "10"
    assert response.headers["X-RateLimit-Remaining"] == "9"
