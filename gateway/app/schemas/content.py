"""Content part models used by multi-modal messages."""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class TextPart(BaseModel):
    """A plain text content part."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["text"] = "text"
    text: str = Field(min_length=1)

    @field_validator("text")
    @classmethod
    def _reject_blank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text part must not be blank")
        return value


class ImageUrlPart(BaseModel):
    """An image referenced by URL."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["image_url"] = "image_url"
    url: str = Field(min_length=1)
    detail: Literal["auto", "low", "high"] | None = None


class ImageBase64Part(BaseModel):
    """An image supplied as base64-encoded data."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["image_base64"] = "image_base64"
    media_type: str = Field(min_length=1, pattern=r"^image/")
    data: str = Field(min_length=1)


class AudioPart(BaseModel):
    """An audio clip supplied either inline or by URL."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["audio"] = "audio"
    media_type: str = Field(min_length=1, pattern=r"^audio/")
    data: str | None = Field(default=None, min_length=1)
    url: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _require_exactly_one_source(self) -> Self:
        if (self.data is None) == (self.url is None):
            raise ValueError("audio part requires exactly one of 'data' or 'url'")
        return self


ContentPart = Annotated[
    TextPart | ImageUrlPart | ImageBase64Part | AudioPart,
    Field(discriminator="type"),
]
