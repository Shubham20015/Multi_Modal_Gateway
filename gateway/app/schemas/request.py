"""Unified request model."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.message import Message
from app.schemas.params import GenerationParams
from app.schemas.routing import RoutingOptions


class UnifiedRequest(BaseModel):
    """The gateway's provider-agnostic chat completion request."""

    model_config = ConfigDict(extra="forbid")

    model: str = Field(min_length=1)
    messages: list[Message] = Field(min_length=1)
    routing: RoutingOptions = Field(default_factory=RoutingOptions)
    params: GenerationParams = Field(default_factory=GenerationParams)
    stream: bool = False
    request_id: str | None = Field(default=None, min_length=1)
