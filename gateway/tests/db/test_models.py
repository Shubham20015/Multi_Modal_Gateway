"""CRUD round-trips for the core gateway tables."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import (
    CredentialScope,
    GatewayApiKey,
    Model,
    ModelPricing,
    Org,
    Provider,
    ProviderCredential,
    RequestLog,
    RoutingPolicy,
    User,
    UserRole,
)


async def test_full_crud_round_trip(session: AsyncSession) -> None:
    org = Org(name="Acme", slug="acme")
    provider = Provider(name="openai", type="openai", base_url="https://api.openai.com/v1")
    session.add_all([org, provider])
    await session.flush()

    user = User(
        org_id=org.id,
        email="dev@acme.test",
        full_name="Dev User",
        role=UserRole.USER,
    )
    session.add(user)
    await session.flush()

    model = Model(
        provider_id=provider.id,
        model_name="gpt-4o",
        alias="gpt-4o",
        capabilities=["vision", "tools", "streaming"],
        input_modalities=["text", "image"],
        context_window=128_000,
        max_output_tokens=16_384,
    )
    session.add(model)
    await session.flush()

    pricing = ModelPricing(
        model_id=model.id,
        input_price_per_1m=Decimal("2.50000000"),
        output_price_per_1m=Decimal("10.00000000"),
        cached_input_price_per_1m=Decimal("1.25000000"),
        per_image_usd=Decimal("0.00300000"),
        per_audio_second_usd=Decimal("0.00060000"),
        effective_from=datetime.now(UTC),
    )
    api_key = GatewayApiKey(
        user_id=user.id,
        org_id=org.id,
        name="dev-key",
        prefix="gw_test_prefix",
        hashed_key="a" * 64,
        requests_per_minute=60,
        tokens_per_minute=100_000,
        budget_usd=Decimal("25.00000000"),
        allowed_models=["gpt-4o", "gpt-4o-mini"],
        expires_at=datetime.now(UTC) + timedelta(days=30),
        revoked=False,
    )
    credential = ProviderCredential(
        provider_id=provider.id,
        owner_scope=CredentialScope.USER,
        user_id=user.id,
        ciphertext="fernet-ciphertext",
        last4="abcd",
        active=True,
    )
    policy = RoutingPolicy(
        name="cheap-with-fallback",
        strategy="cheapest",
        config={"fallbacks": ["gpt-4o-mini"]},
    )
    session.add_all([pricing, api_key, credential, policy])
    await session.flush()

    log = RequestLog(
        request_id="req-1",
        api_key_id=api_key.id,
        model_requested="auto",
        model_used="gpt-4o",
        provider="openai",
        status="succeeded",
        input_tokens=10,
        output_tokens=20,
        cost_usd=Decimal("0.00025000"),
        latency_ms=123,
        fallback_trace=[{"model": "gpt-4o-mini", "status": "failed", "error_code": "429"}],
    )
    session.add(log)
    await session.commit()

    stored_org = await session.get(Org, org.id)
    stored_user = await session.get(User, user.id)
    stored_model = await session.get(Model, model.id)
    stored_price = await session.get(ModelPricing, pricing.id)
    stored_key = await session.get(GatewayApiKey, api_key.id)
    stored_credential = await session.get(ProviderCredential, credential.id)
    stored_policy = await session.get(RoutingPolicy, policy.id)
    stored_log = await session.get(RequestLog, log.id)

    assert stored_org is not None and stored_org.name == "Acme"
    assert stored_user is not None and stored_user.role is UserRole.USER
    assert stored_user.org_id == org.id
    assert stored_model is not None
    assert stored_model.capabilities == ["vision", "tools", "streaming"]
    assert stored_model.input_modalities == ["text", "image"]
    assert stored_price is not None
    assert stored_price.input_price_per_1m == Decimal("2.50000000")
    assert stored_price.output_price_per_1m == Decimal("10.00000000")
    assert stored_price.cached_input_price_per_1m == Decimal("1.25000000")
    assert stored_price.per_image_usd == Decimal("0.00300000")
    assert stored_price.per_audio_second_usd == Decimal("0.00060000")
    assert stored_key is not None and stored_key.prefix == "gw_test_prefix"
    assert stored_key.allowed_models == ["gpt-4o", "gpt-4o-mini"]
    assert stored_key.revoked is False
    assert stored_credential is not None
    assert stored_credential.owner_scope is CredentialScope.USER
    assert stored_credential.ciphertext == "fernet-ciphertext"
    assert stored_policy is not None and stored_policy.config == {"fallbacks": ["gpt-4o-mini"]}
    assert stored_log is not None
    assert stored_log.cost_usd == Decimal("0.00025000")
    assert stored_log.fallback_trace[0]["error_code"] == "429"
    assert stored_log.created_at.tzinfo is not None


async def test_prefix_is_unique(session: AsyncSession) -> None:
    first = GatewayApiKey(name="one", prefix="gw_duplicate", hashed_key="a" * 64)
    session.add(first)
    await session.commit()

    session.add(GatewayApiKey(name="two", prefix="gw_duplicate", hashed_key="b" * 64))
    with pytest.raises(IntegrityError):
        await session.flush()
    await session.rollback()

    count = await session.scalar(select(func.count()).select_from(GatewayApiKey))
    assert count == 1


async def test_credential_scope_constraint(session: AsyncSession) -> None:
    provider = Provider(name="anthropic", type="anthropic")
    session.add(provider)
    await session.flush()

    # A user-scoped credential without a user violates the check constraint.
    session.add(
        ProviderCredential(
            provider_id=provider.id,
            owner_scope=CredentialScope.USER,
            ciphertext="ciphertext",
            last4="wxyz",
        )
    )
    with pytest.raises(IntegrityError):
        await session.flush()
    await session.rollback()


async def test_provider_delete_cascades_to_models(session: AsyncSession) -> None:
    provider = Provider(name="gemini", type="gemini")
    session.add(provider)
    await session.flush()
    session.add(Model(provider_id=provider.id, model_name="gemini-2.5-pro"))
    await session.commit()

    await session.delete(provider)
    await session.commit()

    remaining = await session.scalar(select(func.count()).select_from(Model))
    assert remaining == 0
