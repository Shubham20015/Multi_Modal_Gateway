"""Security hardening middleware and outbound URL validation (GW-408).

``install_hardening`` keeps the app factory readable: it adds the body-size
limit, security headers, strict CORS and (optionally) trusted-host checks.
Everything is opt-in through :class:`~app.core.config.Settings` and idempotent,
so calling it twice cannot stack duplicate middleware.

The SSRF helper is intentionally synchronous and side-effect free apart from
name resolution. It blocks credentials in URLs, non-HTTP schemes, private,
loopback, link-local, multicast, reserved and cloud-metadata addresses. DNS is
resolved twice in production (validate, then connect), so a determined attacker
can still win a DNS-rebinding race; the docstring documents that limit instead
of pretending the check is a sandbox.
"""

from __future__ import annotations

import ipaddress
import json
import socket
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from starlette.types import ASGIApp, Message, Receive, Scope, Send

if TYPE_CHECKING:
    from fastapi import FastAPI

    from app.core.config import Settings

__all__ = [
    "BodySizeLimitMiddleware",
    "SecurityHeadersMiddleware",
    "install_hardening",
    "validate_outbound_url",
]

Resolver = Callable[[str, int], Sequence[str]]

_SECURITY_HEADERS: dict[str, str] = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
    "Cross-Origin-Resource-Policy": "same-site",
}

_METADATA_ADDRESSES = frozenset(
    {
        ipaddress.ip_address("169.254.169.254"),
        ipaddress.ip_address("169.254.170.2"),
        ipaddress.ip_address("100.100.100.200"),
        ipaddress.ip_address("fd00:ec2::254"),
    }
)

_BODY_READ_CHUNK = 64 * 1024


class BodySizeLimitMiddleware:
    """Reject requests whose body exceeds ``max_bytes`` with a 413 envelope.

    Content-Length is checked first. Chunked or unset lengths are enforced by
    consuming the body up to the limit and replaying it to the application, so
    the downstream JSON parser still sees a normal request. Request bodies are
    capped at a few hundred kilobytes in practice; responses (including SSE)
    are never buffered.
    """

    def __init__(self, app: ASGIApp, *, max_bytes: int) -> None:
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        self._app = app
        self._max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        declared = _content_length(scope)
        if declared is not None and declared > self._max_bytes:
            await _send_too_large(send)
            return

        if declared is not None:
            await self._app(scope, receive, send)
            return

        chunks: list[Message] = []
        size = 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                await _send_too_large(send)
                return
            body = message.get("body", b"")
            size += len(body)
            if size > self._max_bytes:
                await _send_too_large(send)
                return
            chunks.append(message)
            if not message.get("more_body", False):
                break

        replay = iter(chunks)

        async def replayed() -> Message:
            try:
                return next(replay)
            except StopIteration:
                return {"type": "http.request", "body": b"", "more_body": False}

        await self._app(scope, replayed, send)


class SecurityHeadersMiddleware:
    """Attach defensive headers to every HTTP response."""

    def __init__(self, app: ASGIApp, *, headers: dict[str, str] | None = None) -> None:
        self._app = app
        self._headers = dict(headers or _SECURITY_HEADERS)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                existing = {name.lower() for name, _ in headers}
                for name, value in self._headers.items():
                    encoded = name.lower().encode("latin-1")
                    if encoded not in existing:
                        headers.append((encoded, value.encode("latin-1")))
                message = {**message, "headers": headers}
            await send(message)

        await self._app(scope, receive, send_with_headers)


def install_hardening(app: FastAPI, settings: Settings) -> None:
    """Install the configured hardening middleware exactly once."""
    if getattr(app.state, "hardening_installed", False):
        return
    app.state.hardening_installed = True

    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.middleware.trustedhost import TrustedHostMiddleware

    allowed_origins = [origin for origin in settings.cors_allowed_origins if origin != "*"]
    if allowed_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=allowed_origins,
            allow_credentials=True,
            allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
            allow_headers=["Authorization", "Content-Type", "Idempotency-Key", "X-Request-ID"],
            expose_headers=[
                "X-Request-ID",
                "X-Model-Used",
                "X-Gateway-Cost-USD",
                "X-Gateway-Cached",
                "X-RateLimit-Limit",
                "X-RateLimit-Remaining",
                "X-RateLimit-Reset",
                "Retry-After",
            ],
            max_age=600,
        )

    if settings.trusted_hosts:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.trusted_hosts)

    app.add_middleware(BodySizeLimitMiddleware, max_bytes=settings.max_request_body_bytes)

    if settings.security_headers_enabled:
        app.add_middleware(SecurityHeadersMiddleware)


def validate_outbound_url(
    url: str,
    *,
    allowed_schemes: Sequence[str] = ("http", "https"),
    resolver: Resolver | None = None,
) -> str:
    """Validate an outbound URL and return it unchanged when it is safe.

    Raises ``ValueError`` for unsupported schemes, embedded credentials, missing
    hosts, metadata addresses, and hosts that resolve to any non-public IP.

    The check is a guard rail, not a complete SSRF defence: DNS is resolved
    once here, while the HTTP client resolves again when it connects. Callers
    that fetch untrusted URLs should also run behind an egress firewall.
    """
    parsed = urlsplit(url)
    scheme = parsed.scheme.lower()
    if scheme not in {item.lower() for item in allowed_schemes}:
        raise ValueError(f"unsupported URL scheme: {scheme or '<missing>'}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("URLs with embedded credentials are not allowed")

    host = parsed.hostname
    if not host:
        raise ValueError("URL has no hostname")
    if host.lower() == "localhost" or host.lower().endswith(".localhost"):
        raise ValueError("localhost is not allowed")

    port = parsed.port or (443 if scheme == "https" else 80)

    literal = _literal_ip(host)
    if literal is not None:
        _reject_ip(literal)
        return url

    resolve = resolver or _resolve_addresses
    try:
        addresses = list(resolve(host, port))
    except OSError as exc:
        raise ValueError(f"could not resolve host: {host}") from exc
    if not addresses:
        raise ValueError(f"could not resolve host: {host}")

    for address in addresses:
        ip = _literal_ip(address)
        if ip is None:
            raise ValueError(f"resolver returned a non-IP address: {address}")
        _reject_ip(ip)
    return url


def _content_length(scope: Scope) -> int | None:
    for name, value in scope.get("headers", []):
        if name == b"content-length":
            try:
                return int(value)
            except ValueError:
                return None
    return None


async def _send_too_large(send: Send) -> None:
    body = json.dumps(
        {
            "code": "request_too_large",
            "message": "Request body exceeds the configured limit.",
            "request_id": None,
            "fallback_trace": [],
        }
    ).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": 413,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


def _literal_ip(value: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    try:
        return ipaddress.ip_address(value)
    except ValueError:
        return None


def _reject_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> None:
    if ip in _METADATA_ADDRESSES:
        raise ValueError(f"cloud metadata address is not allowed: {ip}")
    if ip.is_private:
        raise ValueError(f"private address is not allowed: {ip}")
    if ip.is_loopback:
        raise ValueError(f"loopback address is not allowed: {ip}")
    if ip.is_link_local or ip.is_multicast:
        raise ValueError(f"non-routable address is not allowed: {ip}")
    if ip.is_reserved or ip.is_unspecified:
        raise ValueError(f"reserved address is not allowed: {ip}")
    if not ip.is_global:
        raise ValueError(f"non-public address is not allowed: {ip}")


def _resolve_addresses(host: str, port: int) -> list[str]:
    infos: Any = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return [info[4][0] for info in infos]
