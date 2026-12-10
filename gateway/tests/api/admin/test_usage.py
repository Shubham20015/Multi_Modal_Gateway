"""API tests for the admin logs and usage router (GW-308)."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.api.deps_auth import get_principal
from app.core.interfaces import Principal
from app.db.models import GatewayApiKey, RequestLog
from tests.db import conftest as db_conftest

# Re-export the real-Postgres fixtures into this module so pytest discovers
# them; ``tests/api/admin`` is not a child of ``tests/db``.
clean_database = db_conftest.clean_database
database_url = db_conftest.database_url
engine = db_conftest.engine
schema = db_conftest.schema
session = db_conftest.session

WINDOW_FROM = "2026-06-01T00:00:00+00:00"
WINDOW_TO = "2026-06-02T00:00:00+00:00"


@pytest_asyncio.fixture
async def api_client(
    app: FastAPI,
    engine: AsyncEngine,
) -> AsyncIterator[httpx.AsyncClient]:
    app.state.session_factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    app.dependency_overrides[get_principal] = lambda: Principal(
        key_id="admin-test-key", role="admin"
    )
    transport = httpx.ASGITransport(app=app)
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            yield client
    finally:
        app.dependency_overrides.clear()


def _window() -> dict[str, str]:
    return {"from": WINDOW_FROM, "to": WINDOW_TO}


def _attempt(status: str = "success") -> dict[str, Any]:
    return {"model": "m", "provider": "p", "status": status}


async def _seed_key(session: AsyncSession, name: str = "key") -> GatewayApiKey:
    key = GatewayApiKey(
        name=name,
        prefix=f"gw_{uuid.uuid4().hex[:16]}",
        hashed_key=uuid.uuid4().hex,
    )
    session.add(key)
    await session.commit()
    return key


async def _seed_log(
    session: AsyncSession,
    *,
    key_id: uuid.UUID | None,
    request_id: str | None = None,
    model_requested: str = "model-a",
    model_used: str | None = "model-a",
    provider: str | None = "p1",
    status: str = "success",
    error_code: str | None = None,
    input_tokens: int = 0,
    output_tokens: int = 0,
    cost_usd: Decimal = Decimal("0"),
    latency_ms: int | None = None,
    fallback_trace: list[dict[str, Any]] | None = None,
    created_at: datetime | None = None,
) -> RequestLog:
    log = RequestLog(
        request_id=request_id or uuid.uuid4().hex,
        api_key_id=key_id,
        model_requested=model_requested,
        model_used=model_used,
        provider=provider,
        status=status,
        error_code=error_code,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_usd=cost_usd,
        latency_ms=latency_ms,
        fallback_trace=[] if fallback_trace is None else fallback_trace,
        created_at=created_at or datetime.now(UTC),
    )
    session.add(log)
    await session.commit()
    return log


async def _seed_aggregate_dataset(
    session: AsyncSession,
) -> tuple[GatewayApiKey, GatewayApiKey, list[RequestLog]]:
    key1 = await _seed_key(session, "key-1")
    key2 = await _seed_key(session, "key-2")
    base = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)

    logs = [
        await _seed_log(
            session,
            key_id=key1.id,
            request_id="req-1",
            model_requested="model-a",
            model_used="model-a",
            provider="p1",
            status="success",
            input_tokens=10,
            output_tokens=5,
            cost_usd=Decimal("0.10"),
            latency_ms=100,
            fallback_trace=[_attempt()],
            created_at=base,
        ),
        await _seed_log(
            session,
            key_id=key1.id,
            request_id="req-2",
            model_requested="model-a",
            model_used="model-a",
            provider="p1",
            status="failed",
            error_code="upstream_error",
            input_tokens=20,
            output_tokens=0,
            cost_usd=Decimal("0.20"),
            latency_ms=300,
            fallback_trace=[_attempt("failed"), _attempt()],
            created_at=base + timedelta(minutes=1),
        ),
        await _seed_log(
            session,
            key_id=key1.id,
            request_id="req-3",
            model_requested="model-b",
            model_used="model-b",
            provider="p2",
            status="success",
            input_tokens=30,
            output_tokens=15,
            cost_usd=Decimal("0.30"),
            latency_ms=200,
            fallback_trace=[],
            created_at=base + timedelta(minutes=2),
        ),
        await _seed_log(
            session,
            key_id=key2.id,
            request_id="req-4",
            model_requested="model-b",
            model_used="model-b",
            provider="p2",
            status="success",
            input_tokens=40,
            output_tokens=20,
            cost_usd=Decimal("0.40"),
            latency_ms=400,
            fallback_trace=[_attempt("failed"), _attempt("failed"), _attempt()],
            created_at=base + timedelta(minutes=3),
        ),
    ]
    return key1, key2, logs


def _assert_row(
    row: dict[str, Any],
    *,
    requests: int,
    input_tokens: int,
    output_tokens: int,
    cost: str,
    avg_latency: float,
    error_rate: float,
    fallback_rate: float,
) -> None:
    assert row["requests"] == requests
    assert row["input_tokens"] == input_tokens
    assert row["output_tokens"] == output_tokens
    assert Decimal(row["cost_usd"]) == Decimal(cost)
    assert row["avg_latency_ms"] == pytest.approx(avg_latency)
    assert row["error_rate"] == pytest.approx(error_rate)
    assert row["fallback_rate"] == pytest.approx(fallback_rate)


async def _usage_rows(
    api_client: httpx.AsyncClient,
    group_by: str,
) -> dict[str, dict[str, Any]]:
    response = await api_client.get("/admin/usage", params={"group_by": group_by, **_window()})
    assert response.status_code == 200, response.text
    return {row["key"]: row for row in response.json()}


async def test_logs_filter_by_model_status_provider_and_key(
    api_client: httpx.AsyncClient,
    session: AsyncSession,
) -> None:
    key1, _, _ = await _seed_aggregate_dataset(session)

    all_logs = await api_client.get("/admin/logs", params=_window())
    assert all_logs.status_code == 200, all_logs.text
    body = all_logs.json()
    assert body["total"] == 4
    assert body["limit"] == 50
    assert body["offset"] == 0
    assert [item["request_id"] for item in body["items"]] == [
        "req-4",
        "req-3",
        "req-2",
        "req-1",
    ]

    by_model = await api_client.get("/admin/logs", params={**_window(), "model": "model-a"})
    assert by_model.json()["total"] == 2
    assert {item["request_id"] for item in by_model.json()["items"]} == {
        "req-1",
        "req-2",
    }

    by_status = await api_client.get("/admin/logs", params={**_window(), "status": "failed"})
    assert by_status.json()["total"] == 1
    assert by_status.json()["items"][0]["request_id"] == "req-2"

    by_provider = await api_client.get("/admin/logs", params={**_window(), "provider": "p2"})
    assert by_provider.json()["total"] == 2

    by_key = await api_client.get(
        "/admin/logs",
        params={**_window(), "api_key_id": str(key1.id)},
    )
    assert by_key.json()["total"] == 3


async def test_logs_return_expected_fields(
    api_client: httpx.AsyncClient,
    session: AsyncSession,
) -> None:
    await _seed_aggregate_dataset(session)

    response = await api_client.get("/admin/logs", params=_window())

    item = response.json()["items"][0]
    assert item["request_id"] == "req-4"
    assert item["model_requested"] == "model-b"
    assert item["model_used"] == "model-b"
    assert item["provider"] == "p2"
    assert item["status"] == "success"
    assert item["input_tokens"] == 40
    assert item["output_tokens"] == 20
    assert Decimal(item["cost_usd"]) == Decimal("0.40")
    assert item["latency_ms"] == 400
    assert len(item["fallback_trace"]) == 3
    assert item["created_at"]


async def test_logs_pagination_keeps_total(
    api_client: httpx.AsyncClient,
    session: AsyncSession,
) -> None:
    await _seed_aggregate_dataset(session)

    response = await api_client.get("/admin/logs", params={**_window(), "limit": 2, "offset": 2})

    assert response.status_code == 200
    body = response.json()
    assert body["total"] == 4
    assert body["limit"] == 2
    assert body["offset"] == 2
    assert [item["request_id"] for item in body["items"]] == ["req-2", "req-1"]


async def test_logs_model_matches_requested_or_used(
    api_client: httpx.AsyncClient,
    session: AsyncSession,
) -> None:
    key = await _seed_key(session)
    await _seed_log(
        session,
        key_id=key.id,
        request_id="req-x",
        model_requested="requested-x",
        model_used="used-y",
        created_at=datetime.now(UTC),
    )

    by_used = await api_client.get("/admin/logs", params={"model": "used-y"})
    by_requested = await api_client.get("/admin/logs", params={"model": "requested-x"})

    assert by_used.json()["total"] == 1
    assert by_requested.json()["total"] == 1


async def test_logs_reject_window_over_90_days(
    api_client: httpx.AsyncClient,
) -> None:
    response = await api_client.get(
        "/admin/logs",
        params={
            "from": "2026-01-01T00:00:00+00:00",
            "to": "2026-06-01T00:00:00+00:00",
        },
    )

    assert response.status_code == 422
    assert response.json()["code"] == "validation_error"


async def test_logs_reject_reversed_window(api_client: httpx.AsyncClient) -> None:
    response = await api_client.get(
        "/admin/logs",
        params={"from": WINDOW_TO, "to": WINDOW_FROM},
    )

    assert response.status_code == 422
    assert response.json()["code"] == "validation_error"


async def test_usage_groups_by_model(
    api_client: httpx.AsyncClient,
    session: AsyncSession,
) -> None:
    await _seed_aggregate_dataset(session)

    rows = await _usage_rows(api_client, "model")

    assert set(rows) == {"model-a", "model-b"}
    _assert_row(
        rows["model-a"],
        requests=2,
        input_tokens=30,
        output_tokens=5,
        cost="0.30",
        avg_latency=200.0,
        error_rate=0.5,
        fallback_rate=0.5,
    )
    _assert_row(
        rows["model-b"],
        requests=2,
        input_tokens=70,
        output_tokens=35,
        cost="0.70",
        avg_latency=300.0,
        error_rate=0.0,
        fallback_rate=0.5,
    )


async def test_usage_groups_by_provider(
    api_client: httpx.AsyncClient,
    session: AsyncSession,
) -> None:
    await _seed_aggregate_dataset(session)

    rows = await _usage_rows(api_client, "provider")

    assert set(rows) == {"p1", "p2"}
    _assert_row(
        rows["p1"],
        requests=2,
        input_tokens=30,
        output_tokens=5,
        cost="0.30",
        avg_latency=200.0,
        error_rate=0.5,
        fallback_rate=0.5,
    )
    _assert_row(
        rows["p2"],
        requests=2,
        input_tokens=70,
        output_tokens=35,
        cost="0.70",
        avg_latency=300.0,
        error_rate=0.0,
        fallback_rate=0.5,
    )


async def test_usage_groups_by_key(
    api_client: httpx.AsyncClient,
    session: AsyncSession,
) -> None:
    key1, key2, _ = await _seed_aggregate_dataset(session)

    rows = await _usage_rows(api_client, "key")

    assert set(rows) == {str(key1.id), str(key2.id)}
    _assert_row(
        rows[str(key1.id)],
        requests=3,
        input_tokens=60,
        output_tokens=20,
        cost="0.60",
        avg_latency=200.0,
        error_rate=1 / 3,
        fallback_rate=1 / 3,
    )
    _assert_row(
        rows[str(key2.id)],
        requests=1,
        input_tokens=40,
        output_tokens=20,
        cost="0.40",
        avg_latency=400.0,
        error_rate=0.0,
        fallback_rate=1.0,
    )


async def test_usage_groups_by_day(
    api_client: httpx.AsyncClient,
    session: AsyncSession,
) -> None:
    await _seed_aggregate_dataset(session)

    response = await api_client.get("/admin/usage", params={"group_by": "day", **_window()})

    assert response.status_code == 200, response.text
    rows = response.json()
    assert len(rows) == 1
    assert rows[0]["key"].startswith("2026-06-01T00:00:00")
    _assert_row(
        rows[0],
        requests=4,
        input_tokens=100,
        output_tokens=40,
        cost="1.00",
        avg_latency=250.0,
        error_rate=0.25,
        fallback_rate=0.5,
    )


async def test_usage_defaults_to_last_seven_days(
    api_client: httpx.AsyncClient,
    session: AsyncSession,
) -> None:
    key = await _seed_key(session)
    now = datetime.now(UTC)
    await _seed_log(
        session,
        key_id=key.id,
        request_id="req-old",
        model_requested="old-model",
        model_used="old-model",
        created_at=now - timedelta(days=10),
    )
    await _seed_log(
        session,
        key_id=key.id,
        request_id="req-new",
        model_requested="new-model",
        model_used="new-model",
        created_at=now,
    )

    response = await api_client.get("/admin/usage", params={"group_by": "model"})

    assert response.status_code == 200, response.text
    rows = response.json()
    assert len(rows) == 1
    assert rows[0]["key"] == "new-model"
    assert rows[0]["requests"] == 1


async def test_usage_rejects_window_over_90_days(
    api_client: httpx.AsyncClient,
) -> None:
    now = datetime.now(UTC)
    response = await api_client.get(
        "/admin/usage",
        params={
            "group_by": "model",
            "from": (now - timedelta(days=100)).isoformat(),
            "to": now.isoformat(),
        },
    )

    assert response.status_code == 422
    assert response.json()["code"] == "validation_error"


async def test_usage_rejects_unknown_group_by(
    api_client: httpx.AsyncClient,
) -> None:
    response = await api_client.get("/admin/usage", params={"group_by": "nope"})

    assert response.status_code == 422
    assert response.json()["code"] == "validation_error"


async def test_non_admin_is_forbidden(
    api_client: httpx.AsyncClient,
    app: FastAPI,
) -> None:
    app.dependency_overrides[get_principal] = lambda: Principal(key_id="user-key", role="user")

    logs = await api_client.get("/admin/logs")
    usage = await api_client.get("/admin/usage")

    assert logs.status_code == 403
    assert logs.json()["code"] == "forbidden"
    assert usage.status_code == 403
    assert usage.json()["code"] == "forbidden"
