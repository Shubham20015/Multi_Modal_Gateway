"""HTTP middleware for request correlation.

The middleware is a pure ASGI component so the context variable it binds is
visible to the endpoint and to every log line emitted while handling the
request. It deliberately has no dependency on :mod:`app.main`.
"""

from __future__ import annotations

from uuid import uuid4

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.observability.logging import request_id_var

__all__ = ["RequestIDMiddleware"]

REQUEST_ID_HEADER = "X-Request-ID"


class RequestIDMiddleware:
    """Read or generate ``X-Request-ID`` and expose it for the request."""

    def __init__(self, app: ASGIApp, header_name: str = REQUEST_ID_HEADER) -> None:
        self.app = app
        self.header_name = header_name

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = self._incoming_request_id(scope) or uuid4().hex
        token = request_id_var.set(request_id)

        async def send_with_request_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                headers[self.header_name] = request_id
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        finally:
            request_id_var.reset(token)

    def _incoming_request_id(self, scope: Scope) -> str | None:
        value = Headers(scope=scope).get(self.header_name)
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None
