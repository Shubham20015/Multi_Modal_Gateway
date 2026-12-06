"""SQLAlchemy 2.0 models for the gateway persistence layer.

The schema mirrors section 5 of the architecture plan: tenants, hashed gateway
keys, providers and their encrypted credentials, routable models with pricing,
routing policies and request logs. Costs use ``Numeric(18, 8)`` so sub-cent
prices survive storage without binary floating point drift.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy import Enum as SaEnum
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin


class UserRole(StrEnum):
    """Role assigned to a tenant account."""

    ADMIN = "admin"
    USER = "user"


class CredentialScope(StrEnum):
    """Ownership scope of a stored provider credential."""

    GLOBAL = "global"
    ORG = "org"
    USER = "user"


def _enum_values(enum_cls: type[StrEnum]) -> list[str]:
    return [member.value for member in enum_cls]


def _role_column() -> SaEnum:
    return SaEnum(
        UserRole,
        name="user_role",
        native_enum=False,
        length=16,
        values_callable=_enum_values,
    )


def _scope_column() -> SaEnum:
    return SaEnum(
        CredentialScope,
        name="credential_scope",
        native_enum=False,
        length=16,
        values_callable=_enum_values,
    )


class Org(TimestampMixin, Base):
    """A tenant organisation."""

    __tablename__ = "orgs"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(255), nullable=False, unique=True)
    slug: Mapped[str | None] = mapped_column(String(64), nullable=True, unique=True)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)

    users: Mapped[list[User]] = relationship(back_populates="org")
    api_keys: Mapped[list[GatewayApiKey]] = relationship(back_populates="org")


class User(TimestampMixin, Base):
    """An admin or tenant user account."""

    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    org_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("orgs.id", ondelete="SET NULL"), nullable=True
    )
    email: Mapped[str] = mapped_column(String(320), nullable=False, unique=True)
    full_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    role: Mapped[UserRole] = mapped_column(_role_column(), nullable=False, default=UserRole.USER)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)

    org: Mapped[Org | None] = relationship(back_populates="users")
    api_keys: Mapped[list[GatewayApiKey]] = relationship(back_populates="user")


class GatewayApiKey(TimestampMixin, Base):
    """A hashed gateway API key and its limits.

    Only the prefix and a one-way hash are persisted; the plaintext key is
    returned once at creation time and never stored.
    """

    __tablename__ = "gateway_api_keys"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    org_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("orgs.id", ondelete="SET NULL"), nullable=True
    )
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    prefix: Mapped[str] = mapped_column(String(32), nullable=False, unique=True)
    hashed_key: Mapped[str] = mapped_column(String(128), nullable=False)
    requests_per_minute: Mapped[int | None] = mapped_column(Integer, nullable=True)
    tokens_per_minute: Mapped[int | None] = mapped_column(Integer, nullable=True)
    budget_usd: Mapped[Decimal | None] = mapped_column(Numeric(18, 8), nullable=True)
    allowed_models: Mapped[list[str] | None] = mapped_column(JSONB, nullable=True)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    revoked: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    user: Mapped[User | None] = relationship(back_populates="api_keys")
    org: Mapped[Org | None] = relationship(back_populates="api_keys")
    request_logs: Mapped[list[RequestLog]] = relationship(back_populates="api_key")


class Provider(TimestampMixin, Base):
    """An upstream LLM provider."""

    __tablename__ = "providers"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    type: Mapped[str] = mapped_column(String(64), nullable=False)
    base_url: Mapped[str | None] = mapped_column(String(2048), nullable=True)
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)

    credentials: Mapped[list[ProviderCredential]] = relationship(
        back_populates="provider", cascade="all, delete-orphan"
    )
    models: Mapped[list[Model]] = relationship(
        back_populates="provider", cascade="all, delete-orphan"
    )


class ProviderCredential(TimestampMixin, Base):
    """An encrypted provider key scoped to a global, org or user owner."""

    __tablename__ = "provider_credentials"
    __table_args__ = (
        CheckConstraint(
            "(owner_scope = 'global' AND org_id IS NULL AND user_id IS NULL) "
            "OR (owner_scope = 'org' AND org_id IS NOT NULL AND user_id IS NULL) "
            "OR (owner_scope = 'user' AND user_id IS NOT NULL)",
            name="owner_scope_target",
        ),
        CheckConstraint("length(last4) = 4", name="last4_length"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    provider_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("providers.id", ondelete="CASCADE"), nullable=False
    )
    owner_scope: Mapped[CredentialScope] = mapped_column(
        _scope_column(), nullable=False, default=CredentialScope.GLOBAL
    )
    org_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("orgs.id", ondelete="SET NULL"), nullable=True
    )
    user_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"), nullable=True
    )
    ciphertext: Mapped[str] = mapped_column(Text, nullable=False)
    last4: Mapped[str] = mapped_column(String(4), nullable=False)
    active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    validation_status: Mapped[str | None] = mapped_column(String(32), nullable=True)
    last_validated_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    provider: Mapped[Provider] = relationship(back_populates="credentials")


class Model(TimestampMixin, Base):
    """A routable model exposed by a provider."""

    __tablename__ = "models"
    __table_args__ = (
        UniqueConstraint("provider_id", "model_name", name="uq_models_provider_name"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    provider_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("providers.id", ondelete="CASCADE"), nullable=False
    )
    model_name: Mapped[str] = mapped_column(String(255), nullable=False)
    alias: Mapped[str | None] = mapped_column(String(255), nullable=True, unique=True)
    capabilities: Mapped[list[str]] = mapped_column(
        JSONB, nullable=False, default=list, server_default=text("'[]'::jsonb")
    )
    input_modalities: Mapped[list[str]] = mapped_column(
        JSONB, nullable=False, default=list, server_default=text("'[]'::jsonb")
    )
    context_window: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    max_output_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)

    provider: Mapped[Provider] = relationship(back_populates="models")
    prices: Mapped[list[ModelPricing]] = relationship(
        back_populates="model", cascade="all, delete-orphan"
    )


class ModelPricing(Base):
    """A time-versioned price list for one model."""

    __tablename__ = "model_pricing"
    __table_args__ = (
        Index("ix_model_pricing_model_id_effective_from", "model_id", "effective_from"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    model_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("models.id", ondelete="CASCADE"), nullable=False
    )
    input_price_per_1m: Mapped[Decimal] = mapped_column(Numeric(18, 8), nullable=False)
    output_price_per_1m: Mapped[Decimal] = mapped_column(Numeric(18, 8), nullable=False)
    cached_input_price_per_1m: Mapped[Decimal | None] = mapped_column(Numeric(18, 8), nullable=True)
    per_image_usd: Mapped[Decimal | None] = mapped_column(Numeric(18, 8), nullable=True)
    per_audio_second_usd: Mapped[Decimal | None] = mapped_column(Numeric(18, 8), nullable=True)
    effective_from: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    model: Mapped[Model] = relationship(back_populates="prices")


class RoutingPolicy(TimestampMixin, Base):
    """A named routing strategy and its configuration."""

    __tablename__ = "routing_policies"

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(128), nullable=False, unique=True)
    strategy: Mapped[str] = mapped_column(String(64), nullable=False)
    config: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict, server_default=text("'{}'::jsonb")
    )


class RequestLog(Base):
    """An immutable record of one gateway request."""

    __tablename__ = "request_logs"
    __table_args__ = (
        Index("ix_request_logs_created_at", "created_at"),
        Index("ix_request_logs_api_key_id_created_at", "api_key_id", "created_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    request_id: Mapped[str] = mapped_column(String(128), nullable=False, unique=True)
    api_key_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("gateway_api_keys.id", ondelete="SET NULL"), nullable=True
    )
    model_requested: Mapped[str] = mapped_column(String(255), nullable=False)
    model_used: Mapped[str | None] = mapped_column(String(255), nullable=True)
    provider: Mapped[str | None] = mapped_column(String(64), nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    input_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    cost_usd: Mapped[Decimal] = mapped_column(
        Numeric(18, 8), nullable=False, default=Decimal("0"), server_default=text("0")
    )
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    fallback_trace: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB, nullable=False, default=list, server_default=text("'[]'::jsonb")
    )
    prompt: Mapped[str | None] = mapped_column(Text, nullable=True)
    response: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    api_key: Mapped[GatewayApiKey | None] = relationship(back_populates="request_logs")
