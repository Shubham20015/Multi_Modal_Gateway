"""Google Gemini adapter built on the ``generateContent`` REST API.

The API key is sent through the ``x-goog-api-key`` header only. It never
appears in a URL, a log line or an exception message.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncGenerator
from typing import Any, cast

import httpx

from app.providers.base import Credentials, LLMProvider, ProviderResult
from app.providers.errors import (
    AuthError,
    BadRequestError,
    ContentFilterError,
    ProviderError,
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
    MessageRole,
    StreamChunk,
    TextPart,
    UnifiedRequest,
    Usage,
)

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"

_ROLE_MAP: dict[MessageRole, str] = {
    "user": "user",
    "assistant": "model",
    "tool": "user",
}

_FINISH_REASONS: dict[str, FinishReason] = {
    "STOP": "stop",
    "MAX_TOKENS": "length",
    "SAFETY": "content_filter",
    "RECITATION": "content_filter",
    "BLOCKLIST": "content_filter",
    "PROHIBITED_CONTENT": "content_filter",
    "SPII": "content_filter",
    "IMAGE_SAFETY": "content_filter",
    "MALFORMED_FUNCTION_CALL": "error",
    "UNEXPECTED_TOOL_CALL": "error",
    "LANGUAGE": "stop",
    "OTHER": "stop",
    "FINISH_REASON_UNSPECIFIED": "stop",
}


def _as_dict(value: object) -> dict[str, Any]:
    if isinstance(value, dict):
        return cast(dict[str, Any], value)
    return {}


def _as_list(value: object) -> list[Any]:
    if isinstance(value, list):
        return value
    return []


def _as_int(value: object) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    return 0


def _as_optional_int(value: object) -> int | None:
    if value is None:
        return None
    return _as_int(value)


def _usage_from_metadata(metadata: object) -> Usage:
    data = _as_dict(metadata)
    return Usage(
        input_tokens=_as_int(data.get("promptTokenCount")),
        output_tokens=_as_int(data.get("candidatesTokenCount")),
        cached_input_tokens=_as_optional_int(data.get("cachedContentTokenCount")),
        reasoning_tokens=_as_optional_int(data.get("thoughtsTokenCount")),
    )


def _map_finish_reason(value: object) -> FinishReason:
    if isinstance(value, str):
        return _FINISH_REASONS.get(value.upper(), "stop")
    return "stop"


def _text_parts(parts: object) -> list[ContentPart]:
    output: list[ContentPart] = []
    for part in _as_list(parts):
        text = _as_dict(part).get("text")
        if isinstance(text, str) and text.strip():
            output.append(TextPart(text=text))
    return output


def _block_reason(payload: dict[str, Any]) -> str | None:
    reason = _as_dict(payload.get("promptFeedback")).get("blockReason")
    if isinstance(reason, str) and reason:
        return reason
    return None


@register_provider("gemini")
class GeminiProvider(LLMProvider):
    """Adapter for Google's Gemini generative language API."""

    name = "gemini"

    async def complete(
        self,
        req: UnifiedRequest,
        creds: Credentials,
        model: str,
    ) -> ProviderResult:
        """Run a non-streaming ``generateContent`` call."""
        headers = self._headers(creds)
        body = self._build_body(req)
        started = time.perf_counter()
        try:
            response = await self._client.post(
                self._endpoint(creds, model, "generateContent"),
                headers=headers,
                json=body,
            )
        except Exception as exc:  # translated into the shared taxonomy
            raise self._redact(ensure_provider_error(exc, self.name), creds) from exc
        if not response.is_success:
            raise self._redact(error_from_response(response, self.name), creds)
        latency_ms = int((time.perf_counter() - started) * 1000)
        payload = self._decode(response)
        return self._to_result(payload, req, latency_ms)

    async def stream(
        self,
        req: UnifiedRequest,
        creds: Credentials,
        model: str,
    ) -> AsyncGenerator[StreamChunk, None]:
        """Run ``streamGenerateContent`` and yield unified chunks."""
        headers = self._headers(creds)
        body = self._build_body(req)
        stream_id = req.request_id or f"gemini-{uuid.uuid4().hex}"
        url = self._endpoint(creds, model, "streamGenerateContent") + "?alt=sse"
        try:
            async with self._client.stream("POST", url, headers=headers, json=body) as response:
                if not response.is_success:
                    await response.aread()
                    raise self._redact(error_from_response(response, self.name), creds)
                async for line in response.aiter_lines():
                    chunk = self._stream_chunk(line, model, stream_id)
                    if chunk is not None:
                        yield chunk
        except ProviderError:
            raise
        except Exception as exc:  # translated into the shared taxonomy
            raise self._redact(ensure_provider_error(exc, self.name), creds) from exc

    async def validate_credentials(self, creds: Credentials) -> bool:
        """Return ``True`` when ``GET /models`` succeeds with the key."""
        if not creds.api_key:
            return False
        headers = self._headers(creds)
        try:
            response = await self._client.get(
                f"{self._base_url(creds)}/models",
                headers=headers,
            )
        except Exception as exc:  # translated into the shared taxonomy
            raise self._redact(ensure_provider_error(exc, self.name), creds) from exc
        if response.status_code == 200:
            return True
        if response.status_code in (401, 403):
            return False
        raise self._redact(error_from_response(response, self.name), creds)

    # ------------------------------------------------------------------
    # Request translation
    # ------------------------------------------------------------------

    def _build_body(self, req: UnifiedRequest) -> dict[str, Any]:
        system_chunks: list[str] = []
        contents: list[dict[str, Any]] = []
        for message in req.messages:
            if message.role == "system":
                system_chunks.extend(self._system_text(message))
                continue
            contents.append(
                {
                    "role": _ROLE_MAP[message.role],
                    "parts": [self._part(part) for part in message.content],
                }
            )
        body: dict[str, Any] = {"contents": contents}
        if system_chunks:
            body["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_chunks)}]}
        config = self._generation_config(req)
        if config:
            body["generationConfig"] = config
        return body

    def _system_text(self, message: Message) -> list[str]:
        texts: list[str] = []
        for part in message.content:
            if not isinstance(part, TextPart):
                raise BadRequestError(
                    "gemini system messages may only contain text parts",
                    provider=self.name,
                )
            texts.append(part.text)
        return texts

    def _part(self, part: ContentPart) -> dict[str, Any]:
        if isinstance(part, TextPart):
            return {"text": part.text}
        if isinstance(part, ImageBase64Part):
            return {"inlineData": {"mimeType": part.media_type, "data": part.data}}
        if isinstance(part, ImageUrlPart):
            raise BadRequestError(
                "gemini does not fetch remote image URLs; send an image_base64 part instead",
                provider=self.name,
            )
        if isinstance(part, AudioPart):
            if part.data is None:
                raise BadRequestError(
                    "gemini does not fetch remote audio URLs; send inline audio data instead",
                    provider=self.name,
                )
            return {"inlineData": {"mimeType": part.media_type, "data": part.data}}
        raise BadRequestError(
            f"unsupported content part for gemini: {part.type}",
            provider=self.name,
        )

    def _generation_config(self, req: UnifiedRequest) -> dict[str, Any]:
        params = req.params
        config: dict[str, Any] = {}
        if params.temperature is not None:
            config["temperature"] = params.temperature
        if params.top_p is not None:
            config["topP"] = params.top_p
        if params.max_tokens is not None:
            config["maxOutputTokens"] = params.max_tokens
        if params.stop:
            config["stopSequences"] = list(params.stop)
        if params.response_format == "json":
            config["responseMimeType"] = "application/json"
        if params.seed is not None:
            config["seed"] = params.seed
        return config

    # ------------------------------------------------------------------
    # Response translation
    # ------------------------------------------------------------------

    def _to_result(
        self,
        payload: dict[str, Any],
        req: UnifiedRequest,
        latency_ms: int,
    ) -> ProviderResult:
        block_reason = _block_reason(payload)
        if block_reason is not None:
            raise ContentFilterError(
                f"prompt blocked by safety filters ({block_reason})",
                provider=self.name,
            )
        candidates = _as_list(payload.get("candidates"))
        if not candidates:
            raise ProviderError("gemini returned no candidates", provider=self.name)
        candidate = _as_dict(candidates[0])
        output = _text_parts(_as_dict(candidate.get("content")).get("parts"))
        response_id = payload.get("responseId")
        provider_response_id = (
            response_id if isinstance(response_id, str) and response_id else req.request_id
        )
        return ProviderResult(
            output=output,
            usage=_usage_from_metadata(payload.get("usageMetadata")),
            finish_reason=_map_finish_reason(candidate.get("finishReason")),
            provider_response_id=provider_response_id,
            latency_ms=latency_ms,
        )

    def _stream_chunk(
        self,
        line: str,
        model: str,
        stream_id: str,
    ) -> StreamChunk | None:
        if not line.startswith("data:"):
            return None
        data = line[len("data:") :].strip()
        if not data or data == "[DONE]":
            return None
        payload = self._decode_text(data)
        block_reason = _block_reason(payload)
        if block_reason is not None:
            raise ContentFilterError(
                f"prompt blocked by safety filters ({block_reason})",
                provider=self.name,
            )
        candidates = _as_list(payload.get("candidates"))
        delta: list[ContentPart] = []
        finish_reason: FinishReason | None = None
        if candidates:
            candidate = _as_dict(candidates[0])
            delta = _text_parts(_as_dict(candidate.get("content")).get("parts"))
            raw_finish = candidate.get("finishReason")
            if isinstance(raw_finish, str) and raw_finish:
                finish_reason = _map_finish_reason(raw_finish)
        usage = payload.get("usageMetadata")
        usage_obj = _usage_from_metadata(usage) if usage is not None else None
        if not delta and finish_reason is None and usage_obj is None:
            return None
        return StreamChunk(
            id=stream_id,
            model_used=model,
            provider=self.name,
            delta=delta,
            finish_reason=finish_reason,
            usage=usage_obj,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _headers(self, creds: Credentials) -> dict[str, str]:
        if not creds.api_key:
            raise AuthError("gemini API key is missing", provider=self.name)
        return {
            "x-goog-api-key": creds.api_key,
            "content-type": "application/json",
        }

    def _base_url(self, creds: Credentials) -> str:
        return (creds.base_url or DEFAULT_BASE_URL).rstrip("/")

    def _endpoint(self, creds: Credentials, model: str, method: str) -> str:
        return f"{self._base_url(creds)}/models/{model}:{method}"

    def _decode(self, response: httpx.Response) -> dict[str, Any]:
        try:
            payload = response.json()
        except ValueError as exc:
            raise ProviderError("gemini returned invalid JSON", provider=self.name) from exc
        if not isinstance(payload, dict):
            raise ProviderError(
                "gemini returned an unexpected JSON payload",
                provider=self.name,
            )
        return cast(dict[str, Any], payload)

    def _decode_text(self, data: str) -> dict[str, Any]:
        try:
            payload = json.loads(data)
        except json.JSONDecodeError as exc:
            raise ProviderError(
                "gemini stream contained invalid JSON",
                provider=self.name,
            ) from exc
        if not isinstance(payload, dict):
            raise ProviderError(
                "gemini stream contained an unexpected JSON payload",
                provider=self.name,
            )
        return cast(dict[str, Any], payload)

    def _redact(self, error: ProviderError, creds: Credentials) -> ProviderError:
        """Strip the API key from the message and stored detail."""
        return redact_secret(error, creds.api_key)
