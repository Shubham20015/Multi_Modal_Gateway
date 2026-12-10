"""Tests for gateway API-key authentication and RBAC (GW-207)."""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from fastapi import HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.requests import Request

from app.api import deps_auth
from app.core.config import Settings, get_settings
from app.core.interfaces import Principal
from app.core.security import generate_api_key, hash_api_key
from app.db.models import GatewayApiKey, Org, User, UserRole
from app.db.seed import hash_api_key as legacy_hash_api_key
from app.db.seed import key_prefix, seed_bootstrap_admin
from tests.db import conftest as db_conftest

# Re-export the real-Postgres fixtures into this module so pytest discovers
# them; ``tests/api`` is a sibling of ``tests/db``, not a child.
clean_database = db_conftest.clean_database
database_url = db_conftest.database_url
engine = db_conftest.engine
schema = db_conftest.schema
session = db_conftest.session


@pytest.fixture(autouse=True)
def no_last_used_write(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the request path free of background database writes in tests."""

    async def _noop(key_id: uuid.UUID) -> None:
        return None

    monkeypatch.setattr(deps_auth, "_touch_last_used", _noop)


def _request() -> Request:
    return Request({"type": "http", "method": "GET", "path": "/", "headers": []})


def _token() -> str:
    return f"gw_{uuid.uuid4().hex}"


def _settings() -> Settings:
    return get_settings()


def _master_secret() -> str:
    return _settings().master_encryption_key.get_secret_value()


def _hmac_hash(token: str) -> str:
    return hash_api_key(token, _master_secret())


async def _principal(session: AsyncSession, token: str) -> Principal:
    principal = await deps_auth.get_principal(_request(), f"Bearer {token}", session, _settings())
    await asyncio.sleep(0)
    return principal


async def _principal_for_header(session: AsyncSession, header: str | None) -> Principal:
    return await deps_auth.get_principal(_request(), header, session, _settings())


async def _make_user(
    session: AsyncSession,
    *,
    role: UserRole = UserRole.USER,
    is_active: bool = True,
    org_id: uuid.UUID | None = None,
) -> User:
    user = User(
        email=f"user-{uuid.uuid4().hex}@example.test",
        full_name="Test User",
        role=role,
        is_active=is_active,
        org_id=org_id,
    )
    session.add(user)
    await session.commit()
    return user


async def _make_org(session: AsyncSession, *, is_active: bool = True) -> Org:
    org = Org(name=f"org-{uuid.uuid4().hex}", slug=f"org-{uuid.uuid4().hex}", is_active=is_active)
    session.add(org)
    await session.commit()
    return org


async def _make_key(
    session: AsyncSession,
    token: str,
    *,
    user: User | None = None,
    hashed_key: str | None = None,
    **overrides: object,
) -> GatewayApiKey:
    key = GatewayApiKey(
        name=str(overrides.pop("name", "test-key")),
        prefix=key_prefix(token),
        hashed_key=hashed_key or _hmac_hash(token),
        user_id=user.id if user is not None else None,
        **overrides,
    )
    session.add(key)
    await session.commit()
    return key


async def test_missing_authorization_header(session: AsyncSession) -> None:
    with pytest.raises(HTTPException) as caught:
        await _principal_for_header(session, None)

    assert caught.value.status_code == 401
    assert caught.value.detail["code"] == "unauthorized"
    assert caught.value.headers == {"WWW-Authenticate": "Bearer"}


@pytest.mark.parametrize(
    "header",
    [
        "Basic abc",
        "Bearer",
        "Bearer ",
        "Bearer short",
        "Bearer gw_has spaces inside",
    ],
)
async def test_malformed_authorization_header(session: AsyncSession, header: str) -> None:
    with pytest.raises(HTTPException) as caught:
        await _principal_for_header(session, header)

    assert caught.value.status_code == 401
    assert caught.value.detail["code"] == "unauthorized"


async def test_unknown_key_is_rejected(session: AsyncSession) -> None:
    token = _token()

    with pytest.raises(HTTPException) as caught:
        await _principal(session, token)

    assert caught.value.status_code == 401
    assert token not in json.dumps(caught.value.detail)
    assert caught.value.detail["code"] == "unauthorized"


async def test_valid_hmac_key_returns_principal(session: AsyncSession) -> None:
    org = await _make_org(session)
    user = await _make_user(session, org_id=org.id)
    token = _token()
    await _make_key(session, token, user=user)

    principal = await _principal(session, token)

    assert principal.key_id
    assert principal.role == "user"
    assert principal.user_id == str(user.id)
    assert principal.org_id == str(org.id)
    assert principal.allowed_models is None
    assert principal.requests_per_minute is None
    assert principal.budget_usd is None


async def test_allowed_models_and_limits_are_mapped(session: AsyncSession) -> None:
    user = await _make_user(session)
    token = _token()
    await _make_key(
        session,
        token,
        user=user,
        allowed_models=["gpt-4o", "gpt-4o-mini"],
        requests_per_minute=30,
        budget_usd=Decimal("12.50000000"),
    )

    principal = await _principal(session, token)

    assert principal.allowed_models == frozenset({"gpt-4o", "gpt-4o-mini"})
    assert principal.requests_per_minute == 30
    assert principal.budget_usd == Decimal("12.50000000")


async def test_revoked_key_is_rejected(session: AsyncSession) -> None:
    user = await _make_user(session)
    token = _token()
    await _make_key(session, token, user=user, revoked=True)

    with pytest.raises(HTTPException) as caught:
        await _principal(session, token)

    assert caught.value.status_code == 401


async def test_expired_key_is_rejected(session: AsyncSession) -> None:
    user = await _make_user(session)
    token = _token()
    await _make_key(
        session,
        token,
        user=user,
        expires_at=datetime.now(UTC) - timedelta(seconds=1),
    )

    with pytest.raises(HTTPException) as caught:
        await _principal(session, token)

    assert caught.value.status_code == 401


async def test_inactive_user_is_rejected(session: AsyncSession) -> None:
    user = await _make_user(session, is_active=False)
    token = _token()
    await _make_key(session, token, user=user)

    with pytest.raises(HTTPException) as caught:
        await _principal(session, token)

    assert caught.value.status_code == 401


async def test_inactive_org_is_rejected(session: AsyncSession) -> None:
    org = await _make_org(session, is_active=False)
    user = await _make_user(session, org_id=org.id)
    token = _token()
    await _make_key(session, token, user=user)

    with pytest.raises(HTTPException) as caught:
        await _principal(session, token)

    assert caught.value.status_code == 401


async def test_require_admin_rejects_user_role() -> None:
    with pytest.raises(HTTPException) as caught:
        await deps_auth.require_admin(Principal(key_id="key-1", role="user"))

    assert caught.value.status_code == 403
    assert caught.value.detail["code"] == "forbidden"


async def test_valid_user_key_is_forbidden_from_admin_route(session: AsyncSession) -> None:
    user = await _make_user(session)
    token = _token()
    await _make_key(session, token, user=user)
    principal = await _principal(session, token)

    with pytest.raises(HTTPException) as caught:
        await deps_auth.require_admin(principal)

    assert caught.value.status_code == 403


async def test_require_user_returns_principal(session: AsyncSession) -> None:
    user = await _make_user(session)
    token = _token()
    await _make_key(session, token, user=user)
    principal = await _principal(session, token)

    assert await deps_auth.require_user(principal) is principal


async def test_admin_key_has_admin_role(session: AsyncSession) -> None:
    admin = await _make_user(session, role=UserRole.ADMIN)
    token = _token()
    await _make_key(session, token, user=admin)

    principal = await _principal(session, token)

    assert principal.role == "admin"
    assert await deps_auth.require_admin(principal) is principal


async def test_legacy_sha256_hash_verifies(session: AsyncSession) -> None:
    user = await _make_user(session)
    token = _token()
    await _make_key(session, token, user=user, hashed_key=legacy_hash_api_key(token))

    principal = await _principal(session, token)

    assert principal.user_id == str(user.id)


async def test_salted_sha256_hash_verifies(session: AsyncSession) -> None:
    token, prefix, hashed = generate_api_key()
    assert prefix == key_prefix(token)
    user = await _make_user(session)
    await _make_key(session, token, user=user, hashed_key=hashed)

    principal = await _principal(session, token)

    assert principal.user_id == str(user.id)


async def test_bootstrap_env_key_is_admin_when_no_real_admin_key_exists(
    session: AsyncSession,
) -> None:
    bootstrap_key = _settings().admin_bootstrap_key.get_secret_value()

    principal = await _principal(session, bootstrap_key)

    assert principal.key_id == deps_auth.BOOTSTRAP_PRINCIPAL_ID
    assert principal.role == "admin"
    assert principal.user_id is None
    assert principal.org_id is None


async def test_bootstrap_env_key_stops_working_after_real_admin_key(
    session: AsyncSession,
) -> None:
    admin = await _make_user(session, role=UserRole.ADMIN)
    await _make_key(session, _token(), user=admin, name="real-admin-key")
    bootstrap_key = _settings().admin_bootstrap_key.get_secret_value()

    with pytest.raises(HTTPException) as caught:
        await _principal(session, bootstrap_key)

    assert caught.value.status_code == 401


async def test_seeded_bootstrap_key_verifies_from_database(session: AsyncSession) -> None:
    bootstrap_key = _settings().admin_bootstrap_key.get_secret_value()
    assert await seed_bootstrap_admin(session, bootstrap_key) is True

    principal = await _principal(session, bootstrap_key)

    assert principal.role == "admin"
    assert principal.key_id != deps_auth.BOOTSTRAP_PRINCIPAL_ID


async def test_seeded_bootstrap_key_stops_working_after_real_admin_key(
    session: AsyncSession,
) -> None:
    bootstrap_key = _settings().admin_bootstrap_key.get_secret_value()
    assert await seed_bootstrap_admin(session, bootstrap_key) is True

    admin = await _make_user(session, role=UserRole.ADMIN)
    await _make_key(session, _token(), user=admin, name="real-admin-key")

    with pytest.raises(HTTPException) as caught:
        await _principal(session, bootstrap_key)

    assert caught.value.status_code == 401
