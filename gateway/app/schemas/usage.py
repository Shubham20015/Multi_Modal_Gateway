"""Token usage model."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Usage(BaseModel):
    """Token accounting reported by a provider."""

    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cached_input_tokens: int | None = Field(default=None, ge=0)
    reasoning_tokens: int | None = Field(default=None, ge=0)
