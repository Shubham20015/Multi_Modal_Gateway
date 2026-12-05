"""Scriptable provider fake used by every later story."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

from app.providers.base import Credentials, LLMProvider, ProviderResult
from app.schemas import (
    FinishReason,
    StreamChunk,
    TextPart,
    UnifiedRequest,
    Usage,
)


def make_result(
    text: str = "ok",
    *,
    input_tokens: int = 1,
    output_tokens: int = 1,
    finish_reason: FinishReason = "stop",
    provider_response_id: str = "fake-1",
) -> ProviderResult:
    """Build a fresh successful result for scripts and assertions."""
    return ProviderResult(
        output=[TextPart(text=text)],
        usage=Usage(input_tokens=input_tokens, output_tokens=output_tokens),
        finish_reason=finish_reason,
        provider_response_id=provider_response_id,
        latency_ms=1,
    )


def _default_chunk(index: int, model: str = "fake-model") -> StreamChunk:
    return StreamChunk(
        id="fake-stream",
        model_used=model,
        provider="fake",
        delta=[TextPart(text=f"chunk-{index}")],
    )


def _final_chunk(
    usage: Usage | None = None,
    *,
    model: str = "fake-model",
) -> StreamChunk:
    return StreamChunk(
        id="fake-stream",
        model_used=model,
        provider="fake",
        delta=[],
        finish_reason="stop",
        usage=usage or Usage(input_tokens=1, output_tokens=1),
    )


_Sleep = Callable[[float], Awaitable[None]]


@dataclass(eq=False)
class FakeProvider(LLMProvider):
    """A provider whose behavior is a scripted sequence.

    ``results`` is consumed per :meth:`complete` call. An item may be a
    :class:`ProviderResult`, an exception instance (raised), or a zero-argument
    callable returning either. ``stream_scripts`` holds one chunk script per
    :meth:`stream` call, so a 429 followed by a successful stream is
    expressible. ``sleep`` is injectable so executor tests can avoid real
    delays with a fake clock.
    """

    name = "fake"

    results: list[Any] = field(default_factory=list)
    stream_scripts: list[list[Any]] = field(default_factory=list)
    latency_s: float = 0.0
    credentials_valid: bool = True
    calls: list[tuple[UnifiedRequest, str, Credentials]] = field(default_factory=list)
    stream_calls: list[tuple[UnifiedRequest, str, Credentials]] = field(default_factory=list)
    sleep: _Sleep | None = None

    def __init__(
        self,
        client: Any | None = None,
        results: Sequence[Any] | None = None,
        stream_scripts: Sequence[Sequence[Any]] | None = None,
        latency_s: float = 0.0,
        credentials_valid: bool = True,
        sleep: _Sleep | None = None,
    ) -> None:
        self._client = cast(Any, client)
        self.results = list(results or [])
        self.stream_scripts = [list(script) for script in (stream_scripts or [])]
        self.latency_s = latency_s
        self.credentials_valid = credentials_valid
        self.sleep = sleep
        self.calls = []
        self.stream_calls = []

    async def _maybe_sleep(self) -> None:
        if self.latency_s > 0:
            await (self.sleep or asyncio.sleep)(self.latency_s)

    async def complete(
        self,
        req: UnifiedRequest,
        creds: Credentials,
        model: str,
    ) -> ProviderResult:
        """Return or raise the next scripted item."""
        self.calls.append((req, model, creds))
        await self._maybe_sleep()
        if not self.results:
            return make_result()
        item = self.results.pop(0)
        if callable(item) and not isinstance(item, ProviderResult):
            item = item()
        if isinstance(item, BaseException):
            raise item
        assert isinstance(item, ProviderResult)
        return item

    async def stream(
        self,
        req: UnifiedRequest,
        creds: Credentials,
        model: str,
    ) -> AsyncIterator[StreamChunk]:
        """Yield the next scripted stream, raising any scripted exception."""
        self.stream_calls.append((req, model, creds))
        await self._maybe_sleep()
        script = self.stream_scripts.pop(0) if self.stream_scripts else [None]
        for index, item in enumerate(script):
            if isinstance(item, BaseException):
                raise item
            if item is None:
                yield _default_chunk(index, model)
            else:
                yield item
        if not script or script[-1] is not None:
            yield _final_chunk(model=model)

    async def validate_credentials(self, creds: Credentials) -> bool:
        """Return the configured validation result."""
        return self.credentials_valid


__all__ = ["DEFAULT_RESULT", "FakeProvider", "_final_chunk", "make_result"]

DEFAULT_RESULT = make_result()
