"""Reusable translation between unified schemas and the OpenAI wire format.

This module is shared by :mod:`app.providers.openai` and the future generic
OpenAI-compatible adapter. It contains no HTTP logic and never logs or embeds
credentials.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

from app.providers.base import Credentials, ProviderResult
from app.schemas import (
    AudioPart,
    ContentPart,
    FinishReason,
    GenerationParams,
    ImageBase64Part,
    ImageUrlPart,
    Message,
    TextPart,
    UnifiedRequest,
    Usage,
)

DEFAULT_BASE_URL: Final = "https://api.openai.com/v1"

_FINISH_REASONS: Final[dict[str, FinishReason]] = {
    "stop": "stop",
    "length": "length",
    "content_filter": "content_filter",
    "tool_calls": "tool_calls",
    "function_call": "tool_calls",
    "error": "error",
}

_AUDIO_FORMATS: Final[dict[str, str]] = {
    "audio/wav": "wav",
    "audio/x-wav": "wav",
    "audio/mpeg": "mp3",
    "audio/mp3": "mp3",
    "audio/ogg": "ogg",
    "audio/webm": "webm",
    "audio/flac": "flac",
    "audio/mp4": "m4a",
}


# ---------------------------------------------------------------------------
# Endpoint and authentication helpers
# ---------------------------------------------------------------------------


def resolve_base_url(creds: Credentials) -> str:
    """Return the normalized API base URL for ``creds``."""
    return (creds.base_url or DEFAULT_BASE_URL).rstrip("/")


def require_api_key(creds: Credentials) -> str:
    """Return the API key or raise ``ValueError`` when it is missing."""
    if not creds.api_key:
        raise ValueError("missing OpenAI API key")
    return creds.api_key


def auth_headers(creds: Credentials) -> dict[str, str]:
    """Return request headers. The key is placed only in the header."""
    return {
        "Authorization": f"Bearer {require_api_key(creds)}",
        "Content-Type": "application/json",
    }


# ---------------------------------------------------------------------------
# Message and content translation
# ---------------------------------------------------------------------------


def base64_data_url(part: ImageBase64Part) -> str:
    """Render an inline image as a ``data:`` URL accepted by OpenAI."""
    return f"data:{part.media_type};base64,{part.data}"


def image_url_value(url: str, detail: str | None) -> dict[str, Any]:
    """Build the nested ``image_url`` object for one image part."""
    value: dict[str, Any] = {"url": url}
    if detail is not None:
        value["detail"] = detail
    return value


def audio_part_to_openai(part: AudioPart) -> dict[str, Any]:
    """Translate an audio part to OpenAI's ``input_audio`` block."""
    if part.data is None:
        raise ValueError("OpenAI chat completions does not accept audio URLs")
    fmt = _AUDIO_FORMATS.get(part.media_type, part.media_type.split("/", 1)[-1])
    return {"type": "input_audio", "input_audio": {"data": part.data, "format": fmt}}


def content_part_to_openai(part: ContentPart) -> dict[str, Any]:
    """Translate one unified content part to its OpenAI representation."""
    if isinstance(part, TextPart):
        return {"type": "text", "text": part.text}
    if isinstance(part, ImageUrlPart):
        return {
            "type": "image_url",
            "image_url": image_url_value(part.url, part.detail),
        }
    if isinstance(part, ImageBase64Part):
        return {
            "type": "image_url",
            "image_url": image_url_value(base64_data_url(part), None),
        }
    if isinstance(part, AudioPart):
        return audio_part_to_openai(part)
    raise ValueError(f"unsupported content part: {type(part).__name__}")


def message_content_to_openai(
    parts: Sequence[ContentPart],
) -> str | list[dict[str, Any]]:
    """Collapse text-only content to a string, otherwise return part blocks."""
    if all(isinstance(part, TextPart) for part in parts):
        return "\n".join(part.text for part in parts if isinstance(part, TextPart))
    return [content_part_to_openai(part) for part in parts]


def message_to_openai(message: Message) -> dict[str, Any]:
    """Translate a unified message, preserving system and tool roles."""
    return {
        "role": message.role,
        "content": message_content_to_openai(message.content),
    }


def messages_to_openai(messages: Iterable[Message]) -> list[dict[str, Any]]:
    """Translate every message in a conversation."""
    return [message_to_openai(message) for message in messages]


# ---------------------------------------------------------------------------
# Parameter and payload translation
# ---------------------------------------------------------------------------


def params_to_openai(params: GenerationParams) -> dict[str, Any]:
    """Map unified generation parameters to OpenAI request fields."""
    wire: dict[str, Any] = {}
    if params.max_tokens is not None:
        wire["max_tokens"] = params.max_tokens
    if params.temperature is not None:
        wire["temperature"] = params.temperature
    if params.top_p is not None:
        wire["top_p"] = params.top_p
    if params.stop is not None:
        wire["stop"] = list(params.stop)
    if params.seed is not None:
        wire["seed"] = params.seed
    if params.response_format == "json":
        wire["response_format"] = {"type": "json_object"}
    return wire


def build_payload(
    req: UnifiedRequest,
    model: str,
    *,
    stream: bool,
) -> dict[str, Any]:
    """Build the JSON body for a chat completion request."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages_to_openai(req.messages),
    }
    payload.update(params_to_openai(req.params))
    if stream:
        payload["stream"] = True
        payload["stream_options"] = {"include_usage": True}
    return payload


# ---------------------------------------------------------------------------
# Response and stream parsing
# ---------------------------------------------------------------------------


def map_finish_reason(raw: str | None) -> FinishReason | None:
    """Map an OpenAI ``finish_reason`` to the unified taxonomy."""
    if raw is None:
        return None
    return _FINISH_REASONS.get(raw, "error")


def _optional_int(value: object) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float):
        return int(value) if value >= 0 else None
    return None


def _int(value: object) -> int:
    return _optional_int(value) or 0


def usage_from_payload(payload: object) -> Usage | None:
    """Extract token usage from an OpenAI ``usage`` object."""
    if not isinstance(payload, Mapping) or not payload:
        return None

    prompt_details = payload.get("prompt_tokens_details")
    cached = (
        _optional_int(prompt_details.get("cached_tokens"))
        if isinstance(prompt_details, Mapping)
        else None
    )
    completion_details = payload.get("completion_tokens_details")
    reasoning = (
        _optional_int(completion_details.get("reasoning_tokens"))
        if isinstance(completion_details, Mapping)
        else None
    )
    return Usage(
        input_tokens=_int(payload.get("prompt_tokens")),
        output_tokens=_int(payload.get("completion_tokens")),
        cached_input_tokens=cached,
        reasoning_tokens=reasoning,
    )


def _optional_str(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def _first_choice(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    choices = payload.get("choices")
    if isinstance(choices, list) and choices:
        choice = choices[0]
        if isinstance(choice, Mapping):
            return choice
    return {}


def _text_from_content(content: object) -> str | None:
    if isinstance(content, str):
        return content or None
    if isinstance(content, list):
        pieces = [
            item["text"]
            for item in content
            if isinstance(item, Mapping) and isinstance(item.get("text"), str)
        ]
        joined = "".join(pieces)
        return joined or None
    return None


def extract_message_text(payload: Mapping[str, Any]) -> str | None:
    """Return the assistant text from a non-streaming response."""
    message = _first_choice(payload).get("message")
    if not isinstance(message, Mapping):
        return None
    return _text_from_content(message.get("content"))


def extract_delta_text(payload: Mapping[str, Any]) -> str | None:
    """Return the text delta from a streaming response event."""
    delta = _first_choice(payload).get("delta")
    if not isinstance(delta, Mapping):
        return None
    return _text_from_content(delta.get("content"))


def extract_finish_reason(payload: Mapping[str, Any]) -> FinishReason | None:
    """Return the mapped finish reason carried by a response or event."""
    raw = _first_choice(payload).get("finish_reason")
    return map_finish_reason(raw) if isinstance(raw, str) else None


def extract_id(payload: Mapping[str, Any]) -> str | None:
    """Return the provider response id when present."""
    return _optional_str(payload.get("id"))


def extract_model(payload: Mapping[str, Any]) -> str | None:
    """Return the model name echoed by the provider when present."""
    return _optional_str(payload.get("model"))


def parse_completion(payload: Mapping[str, Any], *, latency_ms: int) -> ProviderResult:
    """Normalize a non-streaming chat completion response."""
    text = extract_message_text(payload)
    usage = usage_from_payload(payload.get("usage")) or Usage(input_tokens=0, output_tokens=0)
    return ProviderResult(
        output=[TextPart(text=text)] if text else [],
        usage=usage,
        finish_reason=extract_finish_reason(payload) or "stop",
        provider_response_id=extract_id(payload),
        latency_ms=latency_ms,
    )


@dataclass(frozen=True)
class StreamEvent:
    """Normalized view of one OpenAI streaming event."""

    id: str | None
    model: str | None
    text: str | None
    finish_reason: FinishReason | None
    usage: Usage | None


def parse_stream_chunk(payload: Mapping[str, Any]) -> StreamEvent:
    """Normalize one decoded streaming payload."""
    return StreamEvent(
        id=extract_id(payload),
        model=extract_model(payload),
        text=extract_delta_text(payload),
        finish_reason=extract_finish_reason(payload),
        usage=usage_from_payload(payload.get("usage")),
    )


def parse_sse_line(line: str) -> Mapping[str, Any] | None:
    """Decode one SSE line, returning ``None`` for blanks and ``[DONE]``."""
    stripped = line.strip()
    if not stripped or stripped.startswith(":"):
        return None
    if not stripped.startswith("data:"):
        return None
    data = stripped[len("data:") :].strip()
    if not data or data == "[DONE]":
        return None
    try:
        decoded = json.loads(data)
    except json.JSONDecodeError as exc:
        raise ValueError("malformed OpenAI stream event") from exc
    if not isinstance(decoded, dict):
        raise ValueError("malformed OpenAI stream event")
    return decoded


__all__ = [
    "DEFAULT_BASE_URL",
    "StreamEvent",
    "audio_part_to_openai",
    "auth_headers",
    "base64_data_url",
    "build_payload",
    "content_part_to_openai",
    "extract_delta_text",
    "extract_finish_reason",
    "extract_id",
    "extract_message_text",
    "extract_model",
    "image_url_value",
    "map_finish_reason",
    "message_content_to_openai",
    "message_to_openai",
    "messages_to_openai",
    "params_to_openai",
    "parse_completion",
    "parse_sse_line",
    "parse_stream_chunk",
    "require_api_key",
    "resolve_base_url",
    "usage_from_payload",
]
