"""Adapter contract shared by every provider implementation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Mapping
from dataclasses import dataclass, field
from typing import Any, ClassVar

import httpx

from app.schemas import ContentPart, FinishReason, StreamChunk, UnifiedRequest, Usage


@dataclass(frozen=True)
class Credentials:
    """Provider credentials plus optional endpoint overrides.

    ``__repr__`` and ``__str__`` never expose the key.
    """

    api_key: str | None = None
    base_url: str | None = None
    extras: Mapping[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:
        masked = None
        if self.api_key:
            masked = f"****{self.api_key[-4:]}" if len(self.api_key) > 8 else "****"
        return (
            f"Credentials(api_key={masked}, "
            f"base_url={self.base_url!r}, extras={sorted(self.extras)})"
        )

    __str__ = __repr__


@dataclass(frozen=True)
class ProviderResult:
    """Normalized result returned by an adapter."""

    output: list[ContentPart]
    usage: Usage
    finish_reason: FinishReason
    provider_response_id: str | None = None
    latency_ms: int = 0


class LLMProvider(ABC):
    """One adapter per provider type.

    Adapters translate the unified request into the provider wire format,
    call the provider through the shared ``httpx.AsyncClient`` and normalize
    the response. They never create their own HTTP client and never raise raw
    ``httpx`` exceptions: every failure goes through
    :mod:`app.providers.errors`.
    """

    name: ClassVar[str] = "base"

    def __init__(self, client: httpx.AsyncClient) -> None:
        self._client = client

    @abstractmethod
    async def complete(
        self,
        req: UnifiedRequest,
        creds: Credentials,
        model: str,
    ) -> ProviderResult:
        """Run a non-streaming completion for ``model``."""

    @abstractmethod
    def stream(
        self,
        req: UnifiedRequest,
        creds: Credentials,
        model: str,
    ) -> AsyncGenerator[StreamChunk, None]:
        """Run a streaming completion, yielding unified chunks."""

    @abstractmethod
    async def validate_credentials(self, creds: Credentials) -> bool:
        """Return ``True`` when a cheap authenticated call succeeds."""
