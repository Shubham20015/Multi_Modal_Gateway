"""Configurable adapter for OpenAI-compatible chat completions APIs.

The adapter covers hosted services such as Mistral, Groq and Together as well
as self-hosted servers such as vLLM and Ollama. Message, payload, usage and
stream translation is delegated to :mod:`app.providers._openai_format`; the
differences between services are expressed as :class:`OpenAICompatibleConfig`
flags read from ``Credentials.extras`` instead of copied code.

Credentials are only ever placed in the ``Authorization`` header and never
included in errors or log lines.
"""

from __future__ import annotations

import time
from collections.abc import AsyncGenerator, Mapping
from dataclasses import dataclass, fields, replace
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

PROVIDER_NAME = "openai_compatible"

_TRUE_STRINGS = frozenset({"true", "1", "yes", "on"})
_FALSE_STRINGS = frozenset({"false", "0", "no", "off"})
_BOOL_KEYS = ("require_auth", "supports_seed", "supports_stream_options")
_STR_KEYS = ("usage_field", "provider_name")


@dataclass(frozen=True)
class OpenAICompatibleConfig:
    """Per-provider quirks expressed as flags rather than copied code."""

    require_auth: bool = True
    supports_seed: bool = True
    supports_stream_options: bool = True
    usage_field: str = "usage"
    provider_name: str = PROVIDER_NAME


def _config_provider_label(extras: Mapping[str, Any]) -> str:
    value = extras.get("provider_name")
    if isinstance(value, str) and value.strip():
        return value.strip()
    return PROVIDER_NAME


def _bool_config(extras: Mapping[str, Any], key: str, provider: str) -> bool | None:
    """Return a validated boolean from ``extras`` or ``None`` when absent."""
    if key not in extras:
        return None
    value = extras[key]
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in _TRUE_STRINGS:
            return True
        if lowered in _FALSE_STRINGS:
            return False
    raise BadRequestError(
        f"invalid {key!r} in provider extras: expected a boolean",
        provider=provider,
    )


def _str_config(extras: Mapping[str, Any], key: str, provider: str) -> str | None:
    """Return a validated non-empty string from ``extras`` or ``None``."""
    if key not in extras:
        return None
    value = extras[key]
    if isinstance(value, str) and value.strip():
        return value.strip()
    raise BadRequestError(
        f"invalid {key!r} in provider extras: expected a non-empty string",
        provider=provider,
    )


def resolve_config(
    creds: Credentials,
    override: OpenAICompatibleConfig | None = None,
) -> OpenAICompatibleConfig:
    """Resolve the effective config for ``creds``.

    ``Credentials.extras`` may supply any subset of the config keys. Fields on
    an explicit ``override`` that differ from the dataclass defaults take
    precedence over extras, so callers can pin quirks per adapter instance
    while still letting a credential record refine the remaining flags.
    """
    extras = dict(creds.extras or {})
    provider = _config_provider_label(extras)

    updates: dict[str, Any] = {}
    for key in _BOOL_KEYS:
        parsed_bool = _bool_config(extras, key, provider)
        if parsed_bool is not None:
            updates[key] = parsed_bool
    for key in _STR_KEYS:
        parsed_str = _str_config(extras, key, provider)
        if parsed_str is not None:
            updates[key] = parsed_str

    effective = replace(OpenAICompatibleConfig(), **updates)
    if override is not None:
        explicit = {
            field.name: getattr(override, field.name)
            for field in fields(OpenAICompatibleConfig)
            if getattr(override, field.name) != field.default
        }
        effective = replace(effective, **explicit)
    return effective


def _extract_path(data: Mapping[str, Any], path: str) -> object:
    """Return the value at a dotted ``path`` inside ``data``."""
    current: object = data
    for segment in path.split("."):
        if not isinstance(current, Mapping):
            return None
        current = current.get(segment)
    return current


def normalize_usage(data: Mapping[str, Any], usage_field: str) -> dict[str, Any]:
    """Copy ``data`` and expose a nested usage object as top-level ``usage``.

    The input mapping is never mutated; callers keep ownership of response
    payloads they may still need.
    """
    normalized = dict(data)
    if usage_field == "usage":
        return normalized
    nested = _extract_path(data, usage_field)
    if nested is not None:
        normalized["usage"] = nested
    return normalized


@register_provider(PROVIDER_NAME)
class OpenAICompatibleProvider(LLMProvider):
    """Adapter for any service exposing OpenAI's chat completions shape."""

    name = PROVIDER_NAME

    def __init__(
        self,
        client: httpx.AsyncClient,
        *,
        config: OpenAICompatibleConfig | None = None,
    ) -> None:
        super().__init__(client)
        self._config = config

    async def complete(
        self,
        req: UnifiedRequest,
        creds: Credentials,
        model: str,
    ) -> ProviderResult:
        """Run a non-streaming completion and normalize the result."""
        started = time.perf_counter()
        config = self._config_for(creds)
        payload = self._payload(req, model, stream=False, config=config)
        response = await self._post(creds, payload, config=config)
        data = self._decode(response, config)
        normalized = normalize_usage(data, config.usage_field)
        latency_ms = int((time.perf_counter() - started) * 1000)
        return openai_format.parse_completion(normalized, latency_ms=latency_ms)

    async def stream(
        self,
        req: UnifiedRequest,
        creds: Credentials,
        model: str,
    ) -> AsyncGenerator[StreamChunk, None]:
        """Stream normalized chunks from the provider's SSE response."""
        config = self._config_for(creds)
        payload = self._payload(req, model, stream=True, config=config)
        headers = self._headers(creds, config)
        url = self._chat_url(creds, config)

        try:
            async with self._client.stream("POST", url, headers=headers, json=payload) as response:
                if response.status_code >= 400:
                    await response.aread()
                    raise redact_secret(
                        error_from_response(response, config.provider_name),
                        creds.api_key,
                    )
                async for line in response.aiter_lines():
                    event = self._decode_line(line, config)
                    if event is None:
                        continue
                    yield StreamChunk(
                        id=event.id or "stream",
                        model_used=event.model or model,
                        provider=config.provider_name,
                        delta=[TextPart(text=event.text)] if event.text else [],
                        finish_reason=event.finish_reason,
                        usage=event.usage,
                    )
        except httpx.HTTPError as exc:
            raise redact_secret(
                error_from_exception(exc, config.provider_name), creds.api_key
            ) from exc

    async def validate_credentials(self, creds: Credentials) -> bool:
        """Check the key with a cheap ``GET /models`` call when auth is used."""
        config = self._config_for(creds)
        if not config.require_auth:
            return True

        try:
            headers = self._headers(creds, config)
        except AuthError:
            return False

        url = f"{self._base_url(creds, config)}/models"
        try:
            response = await self._client.get(url, headers=headers)
        except httpx.HTTPError as exc:
            raise redact_secret(
                error_from_exception(exc, config.provider_name), creds.api_key
            ) from exc

        if response.status_code == 200:
            return True
        if response.status_code in (401, 403):
            return False
        raise redact_secret(error_from_response(response, config.provider_name), creds.api_key)

    # -- internals ---------------------------------------------------------

    def _config_for(self, creds: Credentials) -> OpenAICompatibleConfig:
        return resolve_config(creds, self._config)

    def _payload(
        self,
        req: UnifiedRequest,
        model: str,
        *,
        stream: bool,
        config: OpenAICompatibleConfig,
    ) -> dict[str, Any]:
        try:
            payload = openai_format.build_payload(req, model, stream=stream)
        except ValueError as exc:
            raise BadRequestError(str(exc), provider=config.provider_name) from exc

        if not config.supports_seed:
            payload.pop("seed", None)
        if stream and not config.supports_stream_options:
            payload.pop("stream_options", None)
        return payload

    def _headers(self, creds: Credentials, config: OpenAICompatibleConfig) -> dict[str, str]:
        if not config.require_auth:
            return {"Content-Type": "application/json"}
        try:
            return openai_format.auth_headers(creds)
        except ValueError as exc:
            raise AuthError(str(exc), provider=config.provider_name) from exc

    def _base_url(self, creds: Credentials, config: OpenAICompatibleConfig) -> str:
        raw = creds.base_url
        base = raw.strip().rstrip("/") if isinstance(raw, str) else ""
        if not base:
            raise BadRequestError(
                "missing base_url for openai_compatible provider",
                provider=config.provider_name,
            )
        return base

    def _chat_url(self, creds: Credentials, config: OpenAICompatibleConfig) -> str:
        return f"{self._base_url(creds, config)}/chat/completions"

    async def _post(
        self,
        creds: Credentials,
        payload: dict[str, Any],
        *,
        config: OpenAICompatibleConfig,
    ) -> httpx.Response:
        url = self._chat_url(creds, config)
        headers = self._headers(creds, config)
        try:
            response = await self._client.post(url, headers=headers, json=payload)
        except httpx.HTTPError as exc:
            raise redact_secret(
                error_from_exception(exc, config.provider_name), creds.api_key
            ) from exc

        if response.status_code >= 400:
            raise redact_secret(error_from_response(response, config.provider_name), creds.api_key)
        return response

    def _decode(self, response: httpx.Response, config: OpenAICompatibleConfig) -> dict[str, Any]:
        try:
            data = response.json()
        except ValueError as exc:
            raise ServerError(
                f"invalid JSON from {config.provider_name}",
                provider=config.provider_name,
            ) from exc
        if not isinstance(data, dict):
            raise ServerError(
                f"unexpected {config.provider_name} response",
                provider=config.provider_name,
            )
        return data

    def _decode_line(
        self, line: str, config: OpenAICompatibleConfig
    ) -> openai_format.StreamEvent | None:
        try:
            payload = openai_format.parse_sse_line(line)
        except ValueError as exc:
            raise ProviderError(str(exc), provider=config.provider_name) from exc
        if payload is None:
            return None
        normalized = normalize_usage(payload, config.usage_field)
        return openai_format.parse_stream_chunk(normalized)


__all__ = [
    "OpenAICompatibleConfig",
    "OpenAICompatibleProvider",
    "PROVIDER_NAME",
    "normalize_usage",
    "resolve_config",
]
