"""OpenAI chat completions adapter.

The adapter uses the shared ``httpx.AsyncClient`` injected by the caller and
routes every failure through :mod:`app.providers.errors`. Credentials are only
ever placed in the ``Authorization`` header and never logged.
"""

from __future__ import annotations

import time
from collections.abc import AsyncGenerator
from typing import Any

import httpx

from app.providers import _openai_format as openai_format
from app.providers.base import Credentials, LLMProvider, ProviderResult
from app.providers.errors import (
    AuthError,
    BadRequestError,
    ProviderError,
    ServerError,
    error_from_exception,
    error_from_response,
    redact_secret,
)
from app.providers.registry import register_provider
from app.schemas import StreamChunk, TextPart, UnifiedRequest

PROVIDER_NAME = "openai"


@register_provider(PROVIDER_NAME)
class OpenAIProvider(LLMProvider):
    """Adapter for OpenAI's ``/chat/completions`` API."""

    name = PROVIDER_NAME

    async def complete(
        self,
        req: UnifiedRequest,
        creds: Credentials,
        model: str,
    ) -> ProviderResult:
        """Run a non-streaming completion and normalize the result."""
        started = time.perf_counter()
        payload = self._payload(req, model, stream=False)
        response = await self._post(creds, payload)
        data = self._decode(response)
        latency_ms = int((time.perf_counter() - started) * 1000)
        return openai_format.parse_completion(data, latency_ms=latency_ms)

    async def stream(
        self,
        req: UnifiedRequest,
        creds: Credentials,
        model: str,
    ) -> AsyncGenerator[StreamChunk, None]:
        """Stream normalized chunks from the provider's SSE response."""
        payload = self._payload(req, model, stream=True)
        headers = self._headers(creds)
        url = self._chat_url(creds)

        try:
            async with self._client.stream("POST", url, headers=headers, json=payload) as response:
                if response.status_code >= 400:
                    await response.aread()
                    raise redact_secret(error_from_response(response, PROVIDER_NAME), creds.api_key)
                async for line in response.aiter_lines():
                    event = self._decode_line(line)
                    if event is None:
                        continue
                    yield StreamChunk(
                        id=event.id or "stream",
                        model_used=event.model or model,
                        provider=PROVIDER_NAME,
                        delta=[TextPart(text=event.text)] if event.text else [],
                        finish_reason=event.finish_reason,
                        usage=event.usage,
                    )
        except httpx.HTTPError as exc:
            raise redact_secret(error_from_exception(exc, PROVIDER_NAME), creds.api_key) from exc

    async def validate_credentials(self, creds: Credentials) -> bool:
        """Check the key with a cheap ``GET /models`` call."""
        try:
            headers = self._headers(creds)
        except AuthError:
            return False

        url = f"{openai_format.resolve_base_url(creds)}/models"
        try:
            response = await self._client.get(url, headers=headers)
        except httpx.HTTPError as exc:
            raise redact_secret(error_from_exception(exc, PROVIDER_NAME), creds.api_key) from exc

        if response.status_code == 200:
            return True
        if response.status_code in (401, 403):
            return False
        raise redact_secret(error_from_response(response, PROVIDER_NAME), creds.api_key)

    # -- internals ---------------------------------------------------------

    def _payload(self, req: UnifiedRequest, model: str, *, stream: bool) -> dict[str, Any]:
        try:
            return openai_format.build_payload(req, model, stream=stream)
        except ValueError as exc:
            raise BadRequestError(str(exc), provider=PROVIDER_NAME) from exc

    def _headers(self, creds: Credentials) -> dict[str, str]:
        try:
            return openai_format.auth_headers(creds)
        except ValueError as exc:
            raise AuthError(str(exc), provider=PROVIDER_NAME) from exc

    def _chat_url(self, creds: Credentials) -> str:
        return f"{openai_format.resolve_base_url(creds)}/chat/completions"

    async def _post(self, creds: Credentials, payload: dict[str, Any]) -> httpx.Response:
        try:
            response = await self._client.post(
                self._chat_url(creds),
                headers=self._headers(creds),
                json=payload,
            )
        except httpx.HTTPError as exc:
            raise redact_secret(error_from_exception(exc, PROVIDER_NAME), creds.api_key) from exc

        if response.status_code >= 400:
            raise redact_secret(error_from_response(response, PROVIDER_NAME), creds.api_key)
        return response

    def _decode(self, response: httpx.Response) -> dict[str, Any]:
        try:
            data = response.json()
        except ValueError as exc:
            raise ServerError("invalid JSON from OpenAI", provider=PROVIDER_NAME) from exc
        if not isinstance(data, dict):
            raise ServerError("unexpected OpenAI response", provider=PROVIDER_NAME)
        return data

    @staticmethod
    def _decode_line(line: str) -> openai_format.StreamEvent | None:
        try:
            payload = openai_format.parse_sse_line(line)
        except ValueError as exc:
            raise ProviderError(str(exc), provider=PROVIDER_NAME) from exc
        if payload is None:
            return None
        return openai_format.parse_stream_chunk(payload)


__all__ = ["OpenAIProvider", "PROVIDER_NAME"]
