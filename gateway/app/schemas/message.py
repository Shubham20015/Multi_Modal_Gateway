"""Message model for unified chat requests."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas.content import ContentPart, TextPart

MessageRole = Literal["system", "user", "assistant", "tool"]


class Message(BaseModel):
    """A single conversation message.

    Clients may send ``content`` as a plain string; a before-validator
    normalizes it to ``[TextPart(...)]`` so downstream code can always treat
    content as a list of parts.
    """

    model_config = ConfigDict(extra="forbid")

    role: MessageRole
    content: list[ContentPart] = Field(min_length=1)

    @field_validator("content", mode="before")
    @classmethod
    def _normalize_string_content(cls, value: object) -> object:
        if isinstance(value, str):
            if not value.strip():
                raise ValueError("message content must not be empty")
            return [TextPart(text=value)]
        return value
