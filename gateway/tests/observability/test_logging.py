"""Tests for request-scoped logging and Prometheus metrics."""

from __future__ import annotations

import json

import pytest
import structlog
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.core.middleware import RequestIDMiddleware
from app.observability.logging import (
    bind_request_id,
    clear_request_id,
    configure_logging,
    get_request_id,
)
from app.observability.metrics import (
    llm_circuit_state,
    llm_cost_usd_total,
    llm_fallbacks_total,
    llm_request_duration_seconds,
    llm_requests_total,
    llm_tokens_total,
    router,
)

_TELEMETRY_OFF = {"tracing": False, "logs": False, "metrics": False}


def _build_app() -> FastAPI:
    app = FastAPI(telemetry=_TELEMETRY_OFF)
    app.add_middleware(RequestIDMiddleware)

    @app.get("/ping")
    async def ping() -> dict[str, str]:
        return {"status": "ok"}

    return app


def test_middleware_echoes_incoming_request_id() -> None:
    with TestClient(_build_app()) as client:
        response = client.get("/ping", headers={"X-Request-ID": "incoming-id-123"})

    assert response.status_code == 200
    assert response.headers["x-request-id"] == "incoming-id-123"


def test_middleware_generates_request_id_when_absent() -> None:
    with TestClient(_build_app()) as client:
        response = client.get("/ping")

    generated = response.headers["x-request-id"]
    assert generated
    assert int(generated, 16) >= 0  # uuid4().hex


def test_logs_carry_request_id_during_request(
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging("INFO")

    app = FastAPI(telemetry=_TELEMETRY_OFF)
    app.add_middleware(RequestIDMiddleware)

    @app.get("/log")
    async def log_endpoint() -> dict[str, str | None]:
        structlog.get_logger("test").info("request_handled", path="/log")
        return {"request_id": get_request_id()}

    with TestClient(app) as client:
        response = client.get("/log", headers={"X-Request-ID": "corr-42"})

    assert response.json() == {"request_id": "corr-42"}

    captured = capsys.readouterr().out
    records = [json.loads(line) for line in captured.splitlines() if line.startswith("{")]
    matching = [record for record in records if record.get("event") == "request_handled"]

    assert matching, captured
    assert {record.get("request_id") for record in matching} == {"corr-42"}


def test_request_id_helpers_round_trip() -> None:
    clear_request_id()
    assert get_request_id() is None

    generated = bind_request_id()
    assert get_request_id() == generated

    bind_request_id("explicit")
    assert get_request_id() == "explicit"

    clear_request_id()
    assert get_request_id() is None


def test_metric_labels_are_bounded() -> None:
    expected = {
        llm_requests_total: {"provider", "model", "status"},
        llm_request_duration_seconds: {"provider", "model"},
        llm_tokens_total: {"provider", "model", "direction"},
        llm_cost_usd_total: {"provider", "model"},
        llm_fallbacks_total: {"from_model", "to_model"},
        llm_circuit_state: {"provider"},
    }

    for metric, labels in expected.items():
        assert set(metric._labelnames) == labels  # type: ignore[attr-defined]
        assert "prompt" not in metric._labelnames  # type: ignore[attr-defined]
        assert "user_id" not in metric._labelnames  # type: ignore[attr-defined]


def test_metrics_router_exposes_every_metric_and_content_type() -> None:
    app = FastAPI(telemetry=_TELEMETRY_OFF)
    app.include_router(router)

    with TestClient(app) as client:
        response = client.get("/metrics")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain; version=0.0.4")

    body = response.text
    for name in (
        "llm_requests_total",
        "llm_request_duration_seconds",
        "llm_tokens_total",
        "llm_cost_usd_total",
        "llm_fallbacks_total",
        "llm_circuit_state",
    ):
        assert name in body
