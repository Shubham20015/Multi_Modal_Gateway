"""End-to-end routing scenarios (GW-309).

These tests exercise the running ASGI app with the real database-backed
registry, pricing table, credential resolver and provider adapters. Only the
upstream provider HTTP traffic is mocked with respx, so the wire formats and
error mapping are exercised for real.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import httpx
import pytest_asyncio
import respx
from fastapi import FastAPI
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.api.deps import (
    get_executor,
    get_model_registry,
    get_pricing_table,
    get_request_log_service,
    get_router,
)
from app.api.deps_auth import get_principal
from app.core.config import get_settings
from app.core.crypto import encrypt
from app.core.interfaces import Principal
from app.db.models import (
    CredentialScope,
    Model,
    ModelPricing,
    Provider,
    ProviderCredential,
    User,
    UserRole,
)
from app.db.repositories.pricing import DatabasePricingTable
from app.db.repositories.registry import DatabaseModelRegistry
from app.providers.openai import OpenAIProvider
from app.providers.openai_compatible import OpenAICompatibleProvider
from app.routing.circuit_breaker import InMemoryCircuitBreaker
from app.routing.router import Router
from app.services.credentials import DatabaseCredentialResolver
from app.services.executor import Executor
from app.services.logging import RequestLogRecord
from tests.db import conftest as db_conftest

clean_database = db_conftest.clean_database
database_url = db_conftest.database_url
engine = db_conftest.engine
schema = db_conftest.schema
session = db_conftest.session

OPENAI_BASE = "https://openai.e2e.test/v1"
COMPATIBLE_BASE = "https://compatible.e2e.test/v1"


@dataclass
class RecordingLogs:
    """Collect request logs in memory so tests can inspect them without DB I/O."""

    records: list[RequestLogRecord] = field(default_factory=list)

    def enqueue(self, record: RequestLogRecord) -> None:
        self.records.append(record)


@dataclass
class E2EContext:
    app: FastAPI
    registry: DatabaseModelRegistry
    pricing: DatabasePricingTable
    breaker: InMemoryCircuitBreaker
    logs: RecordingLogs

    async def reload(self) -> None:
        await self.registry.refresh()
        await self.pricing.refresh()

    def set_principal(self, principal: Principal | None = None) -> None:
        resolved = principal or Principal(key_id="e2e-key")
        self.app.dependency_overrides[get_principal] = lambda: resolved


async def _noop_sleep(_seconds: float) -> None:
    await asyncio.sleep(0)


@pytest_asyncio.fixture
async def e2e(
    app: FastAPI,
    engine: Any,
    client: httpx.AsyncClient,
    respx_router: respx.Router,
) -> Any:
    """Wire the real services into the app and return a scenario context."""
    del client, respx_router  # the fixtures must exist; their state is app/global
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    registry = DatabaseModelRegistry(factory)
    pricing = DatabasePricingTable(factory)
    breaker = InMemoryCircuitBreaker(failure_threshold=1)
    resolver = DatabaseCredentialResolver(
        factory,
        get_settings().master_encryption_key.get_secret_value(),
    )
    upstream: httpx.AsyncClient = app.state.http_client
    providers = {
        "openai": OpenAIProvider(upstream),
        "openai_compatible": OpenAICompatibleProvider(upstream),
    }
    router = Router(registry, pricing, breaker)
    executor = Executor(
        providers,
        resolver,
        pricing=pricing,
        breaker=breaker,
        max_attempts=1,
        sleep=_noop_sleep,
        jitter=lambda: 0.0,
    )
    logs = RecordingLogs()

    app.state.session_factory = factory
    app.state.model_registry = registry
    app.state.pricing_table = pricing
    app.state.circuit_breaker = breaker
    app.state.credential_resolver = resolver
    app.state.providers = providers
    app.state.router = router
    app.state.executor = executor
    app.state.request_log_service = logs

    app.dependency_overrides[get_model_registry] = lambda: registry
    app.dependency_overrides[get_pricing_table] = lambda: pricing
    app.dependency_overrides[get_router] = lambda: router
    app.dependency_overrides[get_executor] = lambda: executor
    app.dependency_overrides[get_request_log_service] = lambda: logs

    context = E2EContext(app=app, registry=registry, pricing=pricing, breaker=breaker, logs=logs)
    context.set_principal()
    yield context


async def _provider(
    session: AsyncSession,
    *,
    name: str,
    type_: str,
    base_url: str,
    key: str | None = None,
) -> Provider:
    provider = Provider(name=name, type=type_, base_url=base_url, enabled=True)
    session.add(provider)
    await session.flush()
    if key is not None:
        session.add(
            ProviderCredential(
                provider_id=provider.id,
                owner_scope=CredentialScope.GLOBAL,
                ciphertext=encrypt(
                    key,
                    get_settings().master_encryption_key.get_secret_value(),
                ),
                last4=key[-4:],
                active=True,
            )
        )
    await session.commit()
    return provider


async def _user(session: AsyncSession) -> User:
    user = User(email=f"e2e-{datetime.now(UTC).timestamp()}@example.test", role=UserRole.USER)
    session.add(user)
    await session.commit()
    return user


async def _user_credential(session: AsyncSession, provider: Provider, key: str, user: User) -> None:
    session.add(
        ProviderCredential(
            provider_id=provider.id,
            owner_scope=CredentialScope.USER,
            user_id=user.id,
            ciphertext=encrypt(
                key,
                get_settings().master_encryption_key.get_secret_value(),
            ),
            last4=key[-4:],
            active=True,
        )
    )
    await session.commit()


async def _model(
    session: AsyncSession,
    provider: Provider,
    *,
    name: str,
    alias: str | None = None,
    capabilities: tuple[str, ...] = (),
    modalities: tuple[str, ...] = ("text",),
) -> Model:
    model = Model(
        provider_id=provider.id,
        model_name=name,
        alias=alias,
        capabilities=list(capabilities),
        input_modalities=list(modalities),
        context_window=128_000,
        max_output_tokens=4096,
        enabled=True,
    )
    session.add(model)
    await session.commit()
    return model


async def _price(
    session: AsyncSession,
    model: Model,
    *,
    input_per_1m: str,
    output_per_1m: str,
    effective_from: datetime | None = None,
) -> ModelPricing:
    row = ModelPricing(
        model_id=model.id,
        input_price_per_1m=Decimal(input_per_1m),
        output_price_per_1m=Decimal(output_per_1m),
        effective_from=effective_from or datetime.now(UTC) - timedelta(days=1),
    )
    session.add(row)
    await session.commit()
    return row


def _completion(text: str, *, prompt: int = 10, completion: int = 5) -> dict[str, Any]:
    return {
        "id": "chatcmpl-e2e",
        "object": "chat.completion",
        "created": 0,
        "model": "upstream-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
        },
    }


def _body(model: str = "auto", **routing: Any) -> dict[str, Any]:
    return {
        "model": model,
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}]}],
        "routing": routing,
    }


async def test_cheapest_strategy_routes_to_lowest_price(
    e2e: E2EContext,
    session: AsyncSession,
    client: httpx.AsyncClient,
    respx_router: respx.Router,
) -> None:
    provider = await _provider(
        session, name="openai", type_="openai", base_url=OPENAI_BASE, key="sk-platform"
    )
    expensive = await _model(session, provider, name="expensive-upstream")
    cheap = await _model(session, provider, name="cheap-upstream")
    await _price(session, expensive, input_per_1m="5.00", output_per_1m="10.00")
    await _price(session, cheap, input_per_1m="0.10", output_per_1m="0.20")
    await e2e.reload()
    respx_router.post(f"{OPENAI_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=_completion("cheap wins"))
    )

    response = await client.post("/v1/chat", json=_body(strategy="cheapest"))

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["model_used"] == "cheap-upstream"
    assert payload["output"][0]["text"] == "cheap wins"
    assert Decimal(response.headers["X-Gateway-Cost-USD"]) == Decimal("0.000002")
    assert json.loads(respx_router.calls.last.request.content)["model"] == "cheap-upstream"
    assert len(e2e.logs.records) == 1
    assert e2e.logs.records[0].model_used == "cheap-upstream"


async def test_explicit_model_falls_back_when_primary_errors(
    e2e: E2EContext,
    session: AsyncSession,
    client: httpx.AsyncClient,
    respx_router: respx.Router,
) -> None:
    provider = await _provider(
        session, name="openai", type_="openai", base_url=OPENAI_BASE, key="sk-platform"
    )
    primary = await _model(session, provider, name="primary-upstream")
    backup = await _model(session, provider, name="backup-upstream")
    await _price(session, primary, input_per_1m="0.10", output_per_1m="0.20")
    await _price(session, backup, input_per_1m="0.10", output_per_1m="0.20")
    await e2e.reload()
    respx_router.post(f"{OPENAI_BASE}/chat/completions").mock(
        side_effect=[
            httpx.Response(500, json={"error": {"message": "upstream secret sk-leak"}}),
            httpx.Response(200, json=_completion("backup answered")),
        ]
    )

    response = await client.post(
        "/v1/chat",
        json=_body("primary-upstream", strategy="explicit", fallbacks=["backup-upstream"]),
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["model_used"] == "backup-upstream"
    assert [attempt["status"] for attempt in payload["fallback_trace"]] == ["failed", "success"]
    assert "sk-leak" not in response.text


async def test_vision_request_skips_text_only_model(
    e2e: E2EContext,
    session: AsyncSession,
    client: httpx.AsyncClient,
    respx_router: respx.Router,
) -> None:
    provider = await _provider(
        session, name="openai", type_="openai", base_url=OPENAI_BASE, key="sk-platform"
    )
    text_only = await _model(session, provider, name="text-only-upstream")
    vision = await _model(
        session,
        provider,
        name="vision-upstream",
        capabilities=("vision",),
        modalities=("text", "image"),
    )
    await _price(session, text_only, input_per_1m="0.01", output_per_1m="0.01")
    await _price(session, vision, input_per_1m="1.00", output_per_1m="1.00")
    await e2e.reload()
    route = respx_router.post(f"{OPENAI_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=_completion("a cat"))
    )
    body = {
        "model": "auto",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "what is this?"},
                    {"type": "image_url", "url": "https://example.test/cat.png"},
                ],
            }
        ],
        "routing": {"strategy": "cheapest"},
    }

    response = await client.post("/v1/chat", json=body)

    assert response.status_code == 200, response.text
    assert response.json()["model_used"] == "vision-upstream"
    assert json.loads(route.calls.last.request.content)["model"] == "vision-upstream"


async def test_byok_user_key_overrides_platform_key(
    e2e: E2EContext,
    session: AsyncSession,
    client: httpx.AsyncClient,
    respx_router: respx.Router,
) -> None:
    provider = await _provider(
        session, name="openai", type_="openai", base_url=OPENAI_BASE, key="sk-platform"
    )
    user = await _user(session)
    await _user_credential(session, provider, "sk-personal-user-key", user)
    model = await _model(session, provider, name="upstream")
    await _price(session, model, input_per_1m="0.10", output_per_1m="0.20")
    await e2e.reload()
    route = respx_router.post(f"{OPENAI_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=_completion("ok"))
    )
    e2e.set_principal(Principal(key_id="key-user", user_id=str(user.id)))

    response = await client.post("/v1/chat", json=_body("upstream"))

    assert response.status_code == 200, response.text
    assert route.calls.last.request.headers["authorization"] == "Bearer sk-personal-user-key"


async def test_platform_key_used_without_user_override(
    e2e: E2EContext,
    session: AsyncSession,
    client: httpx.AsyncClient,
    respx_router: respx.Router,
) -> None:
    provider = await _provider(
        session, name="openai", type_="openai", base_url=OPENAI_BASE, key="sk-platform"
    )
    model = await _model(session, provider, name="upstream")
    await _price(session, model, input_per_1m="0.10", output_per_1m="0.20")
    await e2e.reload()
    route = respx_router.post(f"{OPENAI_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=_completion("ok"))
    )

    response = await client.post("/v1/chat", json=_body("upstream"))

    assert response.status_code == 200, response.text
    assert route.calls.last.request.headers["authorization"] == "Bearer sk-platform"


async def test_price_change_applies_only_to_later_requests(
    e2e: E2EContext,
    session: AsyncSession,
    client: httpx.AsyncClient,
    respx_router: respx.Router,
) -> None:
    provider = await _provider(
        session, name="openai", type_="openai", base_url=OPENAI_BASE, key="sk-platform"
    )
    model = await _model(session, provider, name="upstream")
    await _price(
        session,
        model,
        input_per_1m="1.00",
        output_per_1m="0.00",
        effective_from=datetime.now(UTC) - timedelta(days=1),
    )
    await e2e.reload()
    respx_router.post(f"{OPENAI_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=_completion("ok", prompt=1_000_000, completion=0))
    )

    first = await client.post("/v1/chat", json=_body("upstream"))
    assert first.status_code == 200, first.text
    assert Decimal(first.headers["X-Gateway-Cost-USD"]) == Decimal("1.00000000")

    changed_at = datetime.now(UTC)
    await _price(
        session,
        model,
        input_per_1m="2.00",
        output_per_1m="0.00",
        effective_from=changed_at,
    )
    await e2e.reload()

    second = await client.post("/v1/chat", json=_body("upstream"))
    assert second.status_code == 200, second.text
    assert Decimal(second.headers["X-Gateway-Cost-USD"]) == Decimal("2.00000000")


async def test_open_circuit_skips_provider(
    e2e: E2EContext,
    session: AsyncSession,
    client: httpx.AsyncClient,
    respx_router: respx.Router,
) -> None:
    cheap_provider = await _provider(
        session, name="openai", type_="openai", base_url=OPENAI_BASE, key="sk-platform"
    )
    other_provider = await _provider(
        session,
        name="openai_compatible",
        type_="openai_compatible",
        base_url=COMPATIBLE_BASE,
        key="sk-compatible",
    )
    cheap = await _model(session, cheap_provider, name="cheap-upstream")
    pricey = await _model(session, other_provider, name="pricey-upstream")
    await _price(session, cheap, input_per_1m="0.10", output_per_1m="0.20")
    await _price(session, pricey, input_per_1m="9.00", output_per_1m="9.00")
    await e2e.reload()

    e2e.breaker.record_failure("openai", "cheap-upstream")
    assert e2e.breaker.state("openai", "cheap-upstream") == "open"

    openai_route = respx_router.post(f"{OPENAI_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=_completion("should not be called"))
    )
    compatible_route = respx_router.post(f"{COMPATIBLE_BASE}/chat/completions").mock(
        return_value=httpx.Response(200, json=_completion("other provider"))
    )

    response = await client.post("/v1/chat", json=_body(strategy="cheapest"))

    assert response.status_code == 200, response.text
    assert response.json()["model_used"] == "pricey-upstream"
    assert openai_route.calls.call_count == 0
    assert compatible_route.calls.call_count == 1
