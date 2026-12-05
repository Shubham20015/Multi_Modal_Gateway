"""Cheap, swappable token estimation for prompts.

The default backend is deliberately approximate: it never downloads a
tokenizer and stays fast enough to run on every request. It uses about four
characters per token for text, a fixed cost per image part and, when an inline
WAV clip exposes its duration, a per-second audio cost.

For prose, the approximation is typically within roughly 25% of a provider
tokenizer. Call :func:`set_token_backend` with :class:`TiktokenBackend` when an
exact tokenizer is installed and the extra accuracy is worth the cost.
"""

from __future__ import annotations

import base64
import binascii
import importlib
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import ROUND_CEILING, Decimal
from typing import Any, Protocol

from app.schemas import (
    AudioPart,
    ContentPart,
    ImageBase64Part,
    ImageUrlPart,
    Message,
    TextPart,
    UnifiedRequest,
)

__all__ = [
    "AUDIO_TOKENS_PER_SECOND",
    "CHARS_PER_TOKEN",
    "IMAGE_TOKENS",
    "ApproximateTokenBackend",
    "TiktokenBackend",
    "TokenBackend",
    "count_message_tokens",
    "estimate_prompt_tokens",
    "get_token_backend",
    "set_token_backend",
]

#: Default text approximation.
CHARS_PER_TOKEN = 4
#: Fixed overhead charged for one image part.
IMAGE_TOKENS = 85
#: Audio tokens charged per second when a duration can be inferred.
AUDIO_TOKENS_PER_SECOND = 25


class TokenBackend(Protocol):
    """Pluggable token counting implementation."""

    def count_text(self, text: str) -> int:
        """Return the token count for a text fragment."""

    def count_image(self, part: ImageUrlPart | ImageBase64Part) -> int:
        """Return the token count for an image part."""

    def count_audio(self, part: AudioPart) -> int:
        """Return the token count for an audio part."""


@dataclass(frozen=True, slots=True)
class ApproximateTokenBackend:
    """Character-based approximation used by default.

    ``chars_per_token`` is the only text knob. Image parts always cost
    ``image_tokens``. Audio parts cost ``audio_tokens_per_second`` only when
    their duration can be read from an inline WAV payload; otherwise they
    contribute nothing, because the schema does not carry a duration.
    """

    chars_per_token: int = CHARS_PER_TOKEN
    image_tokens: int = IMAGE_TOKENS
    audio_tokens_per_second: int = AUDIO_TOKENS_PER_SECOND

    def __post_init__(self) -> None:
        if self.chars_per_token <= 0:
            raise ValueError("chars_per_token must be positive")
        if self.image_tokens < 0:
            raise ValueError("image_tokens must be non-negative")
        if self.audio_tokens_per_second < 0:
            raise ValueError("audio_tokens_per_second must be non-negative")

    def count_text(self, text: str) -> int:
        if not text:
            return 0
        return (len(text) + self.chars_per_token - 1) // self.chars_per_token

    def count_image(self, part: ImageUrlPart | ImageBase64Part) -> int:
        return self.image_tokens

    def count_audio(self, part: AudioPart) -> int:
        seconds = _audio_duration_seconds(part)
        if seconds is None or seconds <= 0:
            return 0
        tokens = (seconds * self.audio_tokens_per_second).to_integral_value(rounding=ROUND_CEILING)
        return int(tokens)


class TiktokenBackend:
    """Optional exact-text backend built on ``tiktoken``.

    Importing ``tiktoken`` is deferred so the gateway keeps working without the
    optional dependency. Image and audio parts fall back to the same fixed
    costs as :class:`ApproximateTokenBackend`.
    """

    def __init__(
        self,
        encoding_name: str = "cl100k_base",
        *,
        image_tokens: int = IMAGE_TOKENS,
        audio_tokens_per_second: int = AUDIO_TOKENS_PER_SECOND,
    ) -> None:
        module = _load_tiktoken()
        if module is None:
            raise ImportError(
                "tiktoken is not installed; install the optional 'tiktoken' package "
                "to use TiktokenBackend"
            )
        self._encoding: Any = module.get_encoding(encoding_name)
        self._fallback = ApproximateTokenBackend(
            image_tokens=image_tokens,
            audio_tokens_per_second=audio_tokens_per_second,
        )

    def count_text(self, text: str) -> int:
        if not text:
            return 0
        encoded: list[int] = self._encoding.encode(text)
        return len(encoded)

    def count_image(self, part: ImageUrlPart | ImageBase64Part) -> int:
        return self._fallback.count_image(part)

    def count_audio(self, part: AudioPart) -> int:
        return self._fallback.count_audio(part)


def _load_tiktoken() -> Any:
    """Import ``tiktoken`` lazily, returning ``None`` when unavailable."""
    try:
        return importlib.import_module("tiktoken")
    except ImportError:
        return None


def _audio_duration_seconds(part: AudioPart) -> Decimal | None:
    """Return the duration of an inline WAV clip, when it can be parsed."""
    if part.data is None:
        return None
    try:
        raw = base64.b64decode(part.data, validate=False)
    except (binascii.Error, ValueError):
        return None
    return _wav_duration_seconds(raw)


def _wav_duration_seconds(data: bytes) -> Decimal | None:
    """Parse a canonical RIFF/WAVE header and return ``data_size / byte_rate``."""
    if len(data) < 12 or data[0:4] != b"RIFF" or data[8:12] != b"WAVE":
        return None

    position = 12
    byte_rate: int | None = None
    data_size: int | None = None

    while position + 8 <= len(data):
        chunk_id = data[position : position + 4]
        chunk_size = int.from_bytes(data[position + 4 : position + 8], "little")
        position += 8

        if chunk_id == b"fmt " and chunk_size >= 16 and position + chunk_size <= len(data):
            byte_rate = int.from_bytes(data[position + 8 : position + 12], "little")
        elif chunk_id == b"data":
            data_size = min(chunk_size, len(data) - position)
            break

        position += chunk_size + (chunk_size & 1)

    if byte_rate is None or byte_rate <= 0 or data_size is None:
        return None
    return Decimal(data_size) / Decimal(byte_rate)


def _count_part(part: ContentPart, backend: TokenBackend) -> int:
    if isinstance(part, TextPart):
        return backend.count_text(part.text)
    if isinstance(part, (ImageUrlPart, ImageBase64Part)):
        return backend.count_image(part)
    if isinstance(part, AudioPart):
        return backend.count_audio(part)
    return 0


_backend: TokenBackend = ApproximateTokenBackend()


def get_token_backend() -> TokenBackend:
    """Return the process-wide token backend."""
    return _backend


def set_token_backend(backend: TokenBackend | None = None) -> None:
    """Swap the process-wide backend, resetting to the default when ``None``."""
    global _backend
    _backend = backend if backend is not None else ApproximateTokenBackend()


def count_message_tokens(messages: Sequence[Message]) -> int:
    """Return the estimated token count for a sequence of messages."""
    backend = get_token_backend()
    return sum(_count_part(part, backend) for message in messages for part in message.content)


def estimate_prompt_tokens(request: UnifiedRequest) -> int:
    """Return the estimated prompt-token count for ``request``."""
    return count_message_tokens(request.messages)
