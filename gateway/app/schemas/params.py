"""Generation parameters for a unified request."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ResponseFormat = Literal["text", "json"]

StopSequence = Annotated[str, Field(min_length=1)]


class GenerationParams(BaseModel):
    """Sampling and formatting parameters forwarded to the provider."""

    model_config = ConfigDict(extra="forbid")

    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, ge=0, le=1)
    max_tokens: int | None = Field(default=None, gt=0)
    stop: list[StopSequence] | None = None
    seed: int | None = None
    response_format: ResponseFormat = "text"

    @field_validator("stop", mode="before")
    @classmethod
    def _normalize_stop(cls, value: object) -> object:
        if isinstance(value, str):
            return [value]
        return value
