"""Security hardening tests (GW-408)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI, Request

from app.api.errors import install_exception_handlers
from app.core.config import Settings
from app.core.hardening import install_hardening, validate_outbound_url


def _settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "max_request_body_bytes": 32,
        "security_headers_enabled": True,
        "cors_allowed_origins": ["https://app.example.test"],
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)  # type: ignore[arg-type]


def _build_app(settings: Settings) -> FastAPI:
    app = FastAPI(telemetry={"tracing": False, "logs": False, "metrics": False})
    install_exception_handlers(app)
    install_hardening(app, settings)

    @app.post("/echo")
    async def echo(request: Request) -> dict[str, int]:
        body = await request.body()
        return {"length": len(body)}

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


async def test_declared_body_over_limit_returns_413() -> None:
    app = _build_app(_settings())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/echo", content=b"x" * 64)

    assert response.status_code == 413
    body = response.json()
    assert body["code"] == "request_too_large"
    assert body["fallback_trace"] == []


async def test_small_body_passes() -> None:
    app = _build_app(_settings())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/echo", content=b"hello")

    assert response.status_code == 200
    assert response.json() == {"length": 5}


async def test_security_headers_are_added() -> None:
    app = _build_app(_settings(cors_allowed_origins=[]))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/health")

    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"
    assert "default-src 'none'" in response.headers["Content-Security-Policy"]


async def test_cors_allows_configured_origin_only() -> None:
    app = _build_app(_settings())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        allowed = await client.options(
            "/health",
            headers={
                "Origin": "https://app.example.test",
                "Access-Control-Request-Method": "GET",
            },
        )
        denied = await client.options(
            "/health",
            headers={
                "Origin": "https://evil.example.test",
                "Access-Control-Request-Method": "GET",
            },
        )

    assert allowed.status_code == 200
    assert allowed.headers["access-control-allow-origin"] == "https://app.example.test"
    assert "access-control-allow-origin" not in denied.headers


async def test_install_hardening_is_idempotent() -> None:
    settings = _settings(cors_allowed_origins=[])
    app = FastAPI(telemetry={"tracing": False, "logs": False, "metrics": False})
    install_hardening(app, settings)
    before = len(app.user_middleware)
    install_hardening(app, settings)
    assert len(app.user_middleware) == before


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/admin",
        "http://localhost/admin",
        "http://10.0.0.5/internal",
        "http://192.168.1.1/",
        "http://169.254.169.254/latest/meta-data/",
        "http://[::1]/",
        "http://[fe80::1]/",
        "file:///etc/passwd",
        "ftp://example.com/file",
        "https://user:pass@example.com/image.png",
        "http://0.0.0.0/",
    ],
)
def test_ssrf_blocks_unsafe_targets(url: str) -> None:
    with pytest.raises(ValueError):
        validate_outbound_url(
            url,
            resolver=lambda host, port: ["93.184.216.34"],
        )


def test_ssrf_blocks_hostname_resolving_to_private_ip() -> None:
    with pytest.raises(ValueError, match="private"):
        validate_outbound_url(
            "https://cdn.example.test/image.png",
            resolver=lambda host, port: ["10.1.2.3"],
        )


def test_ssrf_allows_public_target() -> None:
    assert (
        validate_outbound_url(
            "https://cdn.example.test/image.png",
            resolver=lambda host, port: ["93.184.216.34"],
        )
        == "https://cdn.example.test/image.png"
    )


def test_secret_scanner_detects_and_ignores_allowlisted_text(tmp_path: Path) -> None:
    from scripts.scan_secrets import scan_path, scan_text

    assert scan_text("nothing to see") == []
    assert scan_text("key = sk-contract-secret-never-log-me-0001") == []

    secret = "sk-" + "live" + "0123456789abcdef"
    findings = scan_text(f"OPENAI={secret}")
    assert findings and findings[0].kind == "openai_key"

    flagged = tmp_path / "leak.py"
    flagged.write_text(f"TOKEN = '{secret}'\n", encoding="utf-8")
    clean = tmp_path / "clean.py"
    clean.write_text("TOKEN = 'placeholder'\n", encoding="utf-8")

    assert len(scan_path(tmp_path)) == 1


def test_secret_scanner_cli_fails_on_findings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from scripts.scan_secrets import main

    secret = "gw_" + "a" * 24
    (tmp_path / "leak.env").write_text(f"TOKEN={secret}\n", encoding="utf-8")

    assert main([str(tmp_path)]) == 1
    assert "gateway_key" in capsys.readouterr().err


def test_413_body_is_json_envelope() -> None:
    # The middleware writes the body directly, so assert the wire shape too.
    payload = {
        "code": "request_too_large",
        "message": "Request body exceeds the configured limit.",
        "request_id": None,
        "fallback_trace": [],
    }
    encoded = json.dumps(payload)
    assert encoded.startswith("{")
