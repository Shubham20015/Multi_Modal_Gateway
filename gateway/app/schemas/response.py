"""Unified response, streaming chunk and error models."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.content import ContentPart
from app.schemas.cost import Cost
from app.schemas.usage import Usage

AttemptStatus = Literal["success", "failed", "skipped"]
FinishReason = Literal["stop", "length", "content_filter", "tool_calls", "error"]


class FallbackAttempt(BaseModel):
    """A single model/provider attempt made while serving a request."""

    model: str
    provider: str
    status: AttemptStatus
    error_code: str | None = None
    latency_ms: int | None = Field(default=None, ge=0)


class UnifiedResponse(BaseModel):
    """The gateway's provider-agnostic chat completion response."""

    id: str
    model_used: str
    provider: str
    output: list[ContentPart]
    usage: Usage
    cost: Cost
    latency_ms: int = Field(ge=0)
    fallback_trace: list[FallbackAttempt] = Field(default_factory=list)
    finish_reason: FinishReason
    cached: bool = False


class StreamChunk(BaseModel):
    """A single chunk of a streaming response."""

    id: str
    model_used: str
    provider: str
    delta: list[ContentPart] = Field(default_factory=list)
    finish_reason: FinishReason | None = None
    usage: Usage | None = None
    cost: Cost | None = None
    fallback_trace: list[FallbackAttempt] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    """A structured error returned by the gateway."""

    code: str
    message: str
    request_id: str | None = None
    fallback_trace: list[FallbackAttempt] = Field(default_factory=list)
