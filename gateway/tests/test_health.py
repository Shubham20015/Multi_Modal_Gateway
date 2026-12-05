"""Smoke tests for the application factory and health endpoint."""

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.core.config import Settings
from app.main import app


def test_health_returns_ok() -> None:
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_lifespan_creates_shared_http_client() -> None:
    with TestClient(app) as client:
        shared = client.app.state.http_client  # type: ignore[attr-defined]

    assert isinstance(shared, httpx.AsyncClient)
    assert shared.is_closed


def test_missing_required_settings_fail_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MASTER_ENCRYPTION_KEY", raising=False)
    monkeypatch.delenv("ADMIN_BOOTSTRAP_KEY", raising=False)

    with pytest.raises(ValidationError) as excinfo:
        Settings(_env_file=None)  # type: ignore[call-arg]

    message = str(excinfo.value)
    assert "master_encryption_key" in message
    assert "admin_bootstrap_key" in message


def test_request_id_is_echoed_and_generated() -> None:
    with TestClient(app) as client:
        explicit = client.get("/health", headers={"X-Request-ID": "req-123"})
        generated = client.get("/health")

    assert explicit.headers["x-request-id"] == "req-123"
    assert generated.headers["x-request-id"]


def test_metrics_is_mounted_when_enabled() -> None:
    with TestClient(app) as client:
        response = client.get("/metrics")

    assert response.status_code == 200
    assert "llm_requests_total" in response.text


def test_metrics_can_be_disabled() -> None:
    from app.main import create_app

    settings = Settings(metrics_enabled=False)
    with TestClient(create_app(settings)) as client:
        response = client.get("/metrics")

    assert response.status_code == 404


def test_builtin_providers_are_loaded_in_lifespan() -> None:
    from app.providers.registry import available_providers

    with TestClient(app):
        names = set(available_providers())

    assert {"openai", "anthropic", "gemini", "openai_compatible"} <= names
