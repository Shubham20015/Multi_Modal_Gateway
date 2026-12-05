"""Tests for the idempotent bootstrap seed script."""

from __future__ import annotations

import sys

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import GatewayApiKey, User, UserRole
from app.db.seed import (
    BOOTSTRAP_ADMIN_EMAIL,
    hash_api_key,
    key_prefix,
    main,
    seed,
    seed_bootstrap_admin,
)

BOOTSTRAP_KEY = "gw_bootstrap_secret_value_123"


async def test_seed_bootstrap_admin_hashes_and_is_idempotent(session: AsyncSession) -> None:
    created = await seed_bootstrap_admin(session, BOOTSTRAP_KEY)
    assert created is True

    key = await session.scalar(select(GatewayApiKey))
    assert key is not None
    assert key.prefix == key_prefix(BOOTSTRAP_KEY)
    assert key.hashed_key == hash_api_key(BOOTSTRAP_KEY)
    assert key.hashed_key != BOOTSTRAP_KEY
    assert BOOTSTRAP_KEY not in key.hashed_key

    admin = await session.scalar(select(User).where(User.email == BOOTSTRAP_ADMIN_EMAIL))
    assert admin is not None
    assert admin.role is UserRole.ADMIN
    assert key.user_id == admin.id

    assert await seed_bootstrap_admin(session, BOOTSTRAP_KEY) is False
    count = await session.scalar(select(func.count()).select_from(GatewayApiKey))
    assert count == 1


async def test_seed_function_accepts_explicit_url_and_key(
    session: AsyncSession, database_url: str
) -> None:
    created = await seed(database_url, BOOTSTRAP_KEY)
    assert created is True

    key = await session.scalar(select(GatewayApiKey))
    assert key is not None
    assert key.prefix == key_prefix(BOOTSTRAP_KEY)
    assert key.hashed_key == hash_api_key(BOOTSTRAP_KEY)


def test_seed_main_is_idempotent(
    clean_database: None,
    database_url: str,
    monkeypatch,
    capsys,
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["seed", "--database-url", database_url, "--admin-key", BOOTSTRAP_KEY],
    )

    main()
    assert "Created bootstrap admin key." in capsys.readouterr().out

    main()
    assert "Bootstrap admin key already exists." in capsys.readouterr().out
