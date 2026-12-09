"""Anthropic Messages API adapter (GW-102)."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncGenerator, AsyncIterator
from typing import Any, cast

import httpx

from app.providers.base import Credentials, LLMProvider, ProviderResult
from app.providers.errors import (
    AuthError,
    BadRequestError,
    ProviderError,
    RateLimitError,
    ServerError,
    ensure_provider_error,
    error_from_response,
    redact_secret,
)
from app.providers.registry import register_provider
from app.schemas import (
    AudioPart,
    ContentPart,
    FinishReason,
    ImageBase64Part,
    ImageUrlPart,
    Message,
    StreamChunk,
    TextPart,
    UnifiedRequest,
    Usage,
)

DEFAULT_BASE_URL = "https://api.anthropic.com/v1"
ANTHROPIC_VERSION = "2023-06-01"
DEFAULT_MAX_TOKENS = 1024

_STOP_REASONS: dict[str, FinishReason] = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "pause_turn": "stop",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "tool_use": "tool_calls",
    "refusal": "content_filter",
    "error": "error",
}

_REDACTED = "***"


def _as_dict(value: object) -> dict[str, Any]:
    return cast("dict[str, Any]", value) if isinstance(value, dict) else {}


def _as_list(value: object) -> list[Any]:
    return value if isinstance(value, list) else []


def _as_optional_str(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


@register_provider("anthropic")
class AnthropicProvider(LLMProvider):
    """Adapter for the Anthropic Messages API.

    ``max_tokens`` is mandatory on the provider side, so a configurable
    default is applied when the unified request omits it.
    """

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        default_max_tokens: int = DEFAULT_MAX_TOKENS,
    ) -> None:
        super().__init__(client)
        if default_max_tokens <= 0:
            raise ValueError("default_max_tokens must be greater than 0")
        self._default_max_tokens = default_max_tokens

    async def complete(
        self,
        req: UnifiedRequest,
        creds: Credentials,
        model: str,
    ) -> ProviderResult:
        """Run a non-streaming Messages API call."""
        payload = self._build_payload(req, model, stream=False)
        url = self._messages_url(creds)
        headers = self._headers(creds)
        started = time.perf_counter()

        try:
            response = await self._client.post(url, json=payload, headers=headers)
        except Exception as exc:
            raise self._as_provider_error(exc, creds) from exc

        if response.is_error:
            raise self._response_error(response, creds)

        try:
            data = _as_dict(response.json())
        except ValueError as exc:
            raise ProviderError("anthropic returned invalid JSON", provider=self.name) from exc

        output: list[ContentPart] = []
        for block in _as_list(data.get("content")):
            block_data = _as_dict(block)
            if block_data.get("type") == "text":
                text = block_data.get("text")
                if isinstance(text, str) and text:
                    output.append(TextPart(text=text))

        return ProviderResult(
            output=output,
            usage=self._map_usage(_as_dict(data.get("usage"))),
            finish_reason=self._map_finish_reason(_as_optional_str(data.get("stop_reason"))),
            provider_response_id=_as_optional_str(data.get("id")),
            latency_ms=max(0, int((time.perf_counter() - started) * 1000)),
        )

    async def stream(
        self,
        req: UnifiedRequest,
        creds: Credentials,
        model: str,
    ) -> AsyncGenerator[StreamChunk, None]:
        """Stream Messages API SSE events as unified chunks.

        Text deltas become chunks immediately; the final chunk carries the
        mapped ``stop_reason`` and the usage accumulated from ``message_start``
        and ``message_delta``.
        """
        payload = self._build_payload(req, model, stream=True)
        url = self._messages_url(creds)
        headers = self._headers(creds, stream=True)
        usage_raw: dict[str, Any] = {}
        message_id: str | None = None
        stop_reason: str | None = None

        try:
            async with self._client.stream("POST", url, json=payload, headers=headers) as response:
                if response.is_error:
                    await response.aread()
                    raise self._response_error(response, creds)

                async for event in self._iter_sse_events(response):
                    event_type = event.get("type")

                    if event_type == "message_start":
                        message = _as_dict(event.get("message"))
                        message_id = _as_optional_str(message.get("id")) or message_id
                        usage_raw.update(_as_dict(message.get("usage")))
                    elif event_type == "content_block_delta":
                        delta = _as_dict(event.get("delta"))
                        if delta.get("type") == "text_delta":
                            text = _as_optional_str(delta.get("text"))
                            if text:
                                yield StreamChunk(
                                    id=message_id or "anthropic-stream",
                                    model_used=model,
                                    provider=self.name,
                                    delta=[TextPart(text=text)],
                                )
                    elif event_type == "message_delta":
                        delta = _as_dict(event.get("delta"))
                        stop_reason = _as_optional_str(delta.get("stop_reason")) or stop_reason
                        usage_raw.update(_as_dict(event.get("usage")))
                    elif event_type == "message_stop":
                        yield self._final_chunk(message_id, model, stop_reason, usage_raw)
                        return
                    elif event_type == "error":
                        raise self._stream_error(_as_dict(event.get("error")), creds)

            # A well-formed stream ends with ``message_stop``; still emit a
            # terminal chunk when the connection closes without one.
            yield self._final_chunk(message_id, model, stop_reason, usage_raw)
        except ProviderError:
            raise
        except Exception as exc:
            raise self._as_provider_error(exc, creds) from exc

    async def validate_credentials(self, creds: Credentials) -> bool:
        """Return ``True`` when ``GET /models`` authenticates."""
        try:
            headers = self._headers(creds)
        except AuthError:
            return False

        url = f"{self._base_url(creds)}/models"
        try:
            response = await self._client.get(url, headers=headers)
        except Exception as exc:
            error = self._as_provider_error(exc, creds)
            if isinstance(error, AuthError):
                return False
            raise error from exc

        if response.status_code == 200:
            return True
        if response.status_code in (401, 403):
            return False
        raise self._response_error(response, creds)

    def _build_payload(
        self,
        req: UnifiedRequest,
        model: str,
        *,
        stream: bool,
    ) -> dict[str, Any]:
        system_text, messages = self._convert_messages(req.messages)
        if not messages:
            raise BadRequestError(
                "anthropic request requires at least one non-system message",
                provider=self.name,
            )

        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": req.params.max_tokens or self._default_max_tokens,
            "messages": messages,
        }
        if system_text:
            payload["system"] = system_text

        params = req.params
        if params.temperature is not None:
            payload["temperature"] = params.temperature
        if params.top_p is not None:
            payload["top_p"] = params.top_p
        if params.stop:
            payload["stop_sequences"] = list(params.stop)
        if stream:
            payload["stream"] = True
        return payload

    def _convert_messages(
        self,
        messages: list[Message],
    ) -> tuple[str | None, list[dict[str, Any]]]:
        system_parts: list[str] = []
        converted: list[dict[str, Any]] = []

        for message in messages:
            if message.role == "system":
                system_parts.extend(self._system_parts(message))
                continue
            if message.role == "tool":
                raise BadRequestError(
                    "anthropic adapter does not support tool messages",
                    provider=self.name,
                )

            role = message.role
            blocks = [self._content_block(part) for part in message.content]
            if converted and converted[-1]["role"] == role:
                converted[-1]["content"].extend(blocks)
            else:
                converted.append({"role": role, "content": blocks})

        system_text = "\n\n".join(system_parts) if system_parts else None
        return system_text, converted

    def _system_parts(self, message: Message) -> list[str]:
        parts: list[str] = []
        for part in message.content:
            if isinstance(part, TextPart):
                parts.append(part.text)
            elif isinstance(part, (ImageBase64Part, ImageUrlPart)):
                raise BadRequestError(
                    "anthropic system prompt supports text only",
                    provider=self.name,
                )
            elif isinstance(part, AudioPart):
                raise BadRequestError(
                    "anthropic adapter does not support audio content",
                    provider=self.name,
                )
            else:
                raise BadRequestError(
                    "unsupported content part for anthropic system prompt",
                    provider=self.name,
                )
        return parts

    def _content_block(self, part: ContentPart) -> dict[str, Any]:
        if isinstance(part, TextPart):
            return {"type": "text", "text": part.text}
        if isinstance(part, ImageBase64Part):
            return {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": part.media_type,
                    "data": part.data,
                },
            }
        if isinstance(part, ImageUrlPart):
            return {
                "type": "image",
                "source": {"type": "url", "url": part.url},
            }
        if isinstance(part, AudioPart):
            raise BadRequestError(
                "anthropic adapter does not support audio content parts",
                provider=self.name,
            )
        raise BadRequestError(
            "unsupported content part for anthropic",
            provider=self.name,
        )

    def _final_chunk(
        self,
        message_id: str | None,
        model: str,
        stop_reason: str | None,
        usage_raw: dict[str, Any],
    ) -> StreamChunk:
        return StreamChunk(
            id=message_id or "anthropic-stream",
            model_used=model,
            provider=self.name,
            finish_reason=self._map_finish_reason(stop_reason),
            usage=self._map_usage(usage_raw),
        )

    @staticmethod
    def _map_finish_reason(stop_reason: str | None) -> FinishReason:
        if stop_reason is None:
            return "stop"
        return _STOP_REASONS.get(stop_reason, "stop")

    @staticmethod
    def _map_usage(raw: dict[str, Any]) -> Usage:
        # Anthropic reports non-cached input separately from cache read and
        # cache creation tokens. The unified field is the total prompt count,
        # with the cache subset exposed for discounted pricing.
        input_tokens = int(raw.get("input_tokens") or 0)
        output_tokens = int(raw.get("output_tokens") or 0)
        cache_read = int(raw.get("cache_read_input_tokens") or 0)
        cache_creation = int(raw.get("cache_creation_input_tokens") or 0)
        cached = cache_read + cache_creation
        has_cache = "cache_read_input_tokens" in raw or "cache_creation_input_tokens" in raw
        return Usage(
            input_tokens=input_tokens + cached,
            output_tokens=output_tokens,
            cached_input_tokens=cached if has_cache else None,
        )

    @staticmethod
    async def _iter_sse_events(
        response: httpx.Response,
    ) -> AsyncIterator[dict[str, Any]]:
        data_lines: list[str] = []
        async for line in response.aiter_lines():
            if line == "":
                event = AnthropicProvider._parse_sse_data(data_lines)
                data_lines = []
                if event is not None:
                    yield event
                continue
            if line.startswith(":"):
                continue
            field, _, value = line.partition(":")
            if field == "data":
                data_lines.append(value.strip())

        # Tolerate a final event that is not followed by a blank line.
        event = AnthropicProvider._parse_sse_data(data_lines)
        if event is not None:
            yield event

    @staticmethod
    def _parse_sse_data(lines: list[str]) -> dict[str, Any] | None:
        if not lines:
            return None
        raw = "\n".join(lines)
        if raw == "[DONE]":
            return None
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return None
        return _as_dict(parsed) if isinstance(parsed, dict) else None

    def _base_url(self, creds: Credentials) -> str:
        return (creds.base_url or DEFAULT_BASE_URL).rstrip("/")

    def _messages_url(self, creds: Credentials) -> str:
        return f"{self._base_url(creds)}/messages"

    def _headers(
        self,
        creds: Credentials,
        *,
        stream: bool = False,
    ) -> dict[str, str]:
        if not creds.api_key:
            raise AuthError("anthropic API key is not configured", provider=self.name)
        headers = {
            "x-api-key": creds.api_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "content-type": "application/json",
        }
        if stream:
            headers["accept"] = "text/event-stream"
        return headers

    def _as_provider_error(self, exc: Exception, creds: Credentials) -> ProviderError:
        return self._sanitize(ensure_provider_error(exc, self.name), creds)

    def _response_error(self, response: httpx.Response, creds: Credentials) -> ProviderError:
        return self._sanitize(error_from_response(response, self.name), creds)

    def _stream_error(self, payload: dict[str, Any], creds: Credentials) -> ProviderError:
        error_type = _as_optional_str(payload.get("type")) or "api_error"
        message = _as_optional_str(payload.get("message")) or "anthropic stream error"

        error: ProviderError
        if error_type in ("authentication_error", "permission_error"):
            error = AuthError(message, provider=self.name)
        elif error_type == "invalid_request_error":
            error = BadRequestError(message, provider=self.name)
        elif error_type == "rate_limit_error":
            error = RateLimitError(message, provider=self.name)
        elif error_type in ("overloaded_error", "api_error"):
            error = ServerError(message, provider=self.name)
        else:
            error = ProviderError(message, provider=self.name)
        return self._sanitize(error, creds)

    @staticmethod
    def _sanitize(error: ProviderError, creds: Credentials) -> ProviderError:
        return redact_secret(error, creds.api_key, replacement=_REDACTED)
