"""Tests for the database credential resolver (GW-204)."""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from datetime import UTC, datetime, timedelta

import pytest
import pytest_asyncio
from cryptography.fernet import Fernet
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool

from app.core.config import Settings
from app.core.crypto import decrypt, encrypt
from app.core.interfaces import CredentialResolver, Principal
from app.db.base import Base
from app.db.models import (
    CredentialScope,
    Org,
    Provider,
    ProviderCredential,
    User,
)
from app.services.credentials import (
    CredentialsService,
    DatabaseCredentialResolver,
    seed_from_settings,
    seed_platform_credentials,
)

DEFAULT_TEST_DATABASE_URL = "postgresql+asyncpg://gateway:gateway@127.0.0.1:55432/gateway_test"
PROVIDER = "openai"


def _new_engine(url: str) -> AsyncEngine:
    return create_async_engine(
        url,
        poolclass=NullPool,
        connect_args={"timeout": 5.0},
    )


@pytest.fixture(scope="module")
def database_url() -> str:
    return os.environ.get("TEST_DATABASE_URL", DEFAULT_TEST_DATABASE_URL)


@pytest.fixture(scope="module")
def schema(database_url: str) -> Iterator[None]:
    async def create() -> None:
        engine = _new_engine(database_url)
        try:
            async with engine.begin() as connection:
                await connection.run_sync(Base.metadata.create_all)
        finally:
            await engine.dispose()

    try:
        asyncio.run(create())
    except Exception as exc:  # pragma: no cover - environment guard
        pytest.skip(
            f"PostgreSQL is unreachable at {database_url!r}: {exc}. "
            "Start the test container or set TEST_DATABASE_URL."
        )

    yield


@pytest_asyncio.fixture
async def engine(schema: None, database_url: str) -> AsyncIterator[AsyncEngine]:
    engine = _new_engine(database_url)
    tables = ", ".join(f'"{table.name}"' for table in Base.metadata.sorted_tables)
    try:
        async with engine.begin() as connection:
            await connection.execute(text(f"TRUNCATE TABLE {tables} RESTART IDENTITY CASCADE"))
        yield engine
    finally:
        await engine.dispose()


@pytest_asyncio.fixture
async def session(engine: AsyncEngine) -> AsyncIterator[AsyncSession]:
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    async with factory() as db_session:
        yield db_session


@pytest.fixture
def encryption_key() -> str:
    return Fernet.generate_key().decode()


def make_resolver(
    engine: AsyncEngine,
    encryption_key: str,
    *,
    cache_ttl_s: float = 30.0,
    clock: Callable[[], float] | None = None,
) -> DatabaseCredentialResolver:
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    return DatabaseCredentialResolver(
        factory,
        encryption_key,
        cache_ttl_s=cache_ttl_s,
        clock=clock or time.monotonic,
    )


def make_principal(user: User | None, org: Org | None) -> Principal:
    return Principal(
        key_id="test-key",
        user_id=str(user.id) if user is not None else None,
        org_id=str(org.id) if org is not None else None,
    )


async def create_scope(
    session: AsyncSession,
) -> tuple[Provider, Org, User]:
    org = Org(name=f"org-{uuid.uuid4().hex[:12]}")
    provider = Provider(name=PROVIDER, type=PROVIDER, base_url="https://api.openai.test/v1")
    session.add_all([org, provider])
    await session.flush()

    user = User(org_id=org.id, email=f"user-{uuid.uuid4().hex[:12]}@example.test")
    session.add(user)
    await session.commit()
    return provider, org, user


def credential(
    provider: Provider,
    scope: CredentialScope,
    ciphertext: str,
    *,
    org: Org | None = None,
    user: User | None = None,
    active: bool = True,
    expires_at: datetime | None = None,
) -> ProviderCredential:
    return ProviderCredential(
        provider_id=provider.id,
        owner_scope=scope,
        org_id=org.id if org is not None else None,
        user_id=user.id if user is not None else None,
        ciphertext=ciphertext,
        last4="cred",
        active=active,
        expires_at=expires_at,
    )


async def test_user_key_wins_over_org_and_global(
    session: AsyncSession, engine: AsyncEngine, encryption_key: str
) -> None:
    provider, org, user = await create_scope(session)
    session.add_all(
        [
            credential(provider, CredentialScope.GLOBAL, encrypt("sk-global-0001", encryption_key)),
            credential(
                provider,
                CredentialScope.ORG,
                encrypt("sk-org-0002", encryption_key),
                org=org,
            ),
            credential(
                provider,
                CredentialScope.USER,
                encrypt("sk-user-0003", encryption_key),
                user=user,
            ),
        ]
    )
    await session.commit()

    resolver = make_resolver(engine, encryption_key)
    creds = await resolver.resolve(make_principal(user, org), PROVIDER)

    assert creds is not None
    assert creds.api_key == "sk-user-0003"


async def test_org_key_wins_when_user_key_is_missing(
    session: AsyncSession, engine: AsyncEngine, encryption_key: str
) -> None:
    provider, org, user = await create_scope(session)
    session.add_all(
        [
            credential(provider, CredentialScope.GLOBAL, encrypt("sk-global-0001", encryption_key)),
            credential(
                provider,
                CredentialScope.ORG,
                encrypt("sk-org-0002", encryption_key),
                org=org,
            ),
        ]
    )
    await session.commit()

    creds = await make_resolver(engine, encryption_key).resolve(make_principal(user, org), PROVIDER)

    assert creds is not None
    assert creds.api_key == "sk-org-0002"


async def test_global_key_is_the_last_resort(
    session: AsyncSession, engine: AsyncEngine, encryption_key: str
) -> None:
    provider, org, user = await create_scope(session)
    session.add(
        credential(provider, CredentialScope.GLOBAL, encrypt("sk-global-0001", encryption_key))
    )
    await session.commit()

    creds = await make_resolver(engine, encryption_key).resolve(make_principal(user, org), PROVIDER)

    assert creds is not None
    assert creds.api_key == "sk-global-0001"


async def test_resolve_returns_none_without_usable_credentials(
    session: AsyncSession, engine: AsyncEngine, encryption_key: str
) -> None:
    _, org, user = await create_scope(session)
    resolver = make_resolver(engine, encryption_key)

    assert await resolver.resolve(make_principal(user, org), PROVIDER) is None
    # The miss is cached too, so a second lookup stays ``None``.
    assert await resolver.resolve(make_principal(user, org), PROVIDER) is None


async def test_inactive_and_expired_credentials_are_skipped(
    session: AsyncSession, engine: AsyncEngine, encryption_key: str
) -> None:
    provider, org, user = await create_scope(session)
    session.add_all(
        [
            credential(
                provider,
                CredentialScope.USER,
                encrypt("sk-expired-0001", encryption_key),
                user=user,
                expires_at=datetime.now(UTC) - timedelta(days=1),
            ),
            credential(
                provider,
                CredentialScope.ORG,
                encrypt("sk-inactive-0002", encryption_key),
                org=org,
                active=False,
            ),
            credential(provider, CredentialScope.GLOBAL, encrypt("sk-active-0003", encryption_key)),
        ]
    )
    await session.commit()

    creds = await make_resolver(engine, encryption_key).resolve(make_principal(user, org), PROVIDER)

    assert creds is not None
    assert creds.api_key == "sk-active-0003"


async def test_disabled_provider_is_ignored(
    session: AsyncSession, engine: AsyncEngine, encryption_key: str
) -> None:
    provider, org, user = await create_scope(session)
    provider.enabled = False
    session.add(
        credential(provider, CredentialScope.GLOBAL, encrypt("sk-global-0001", encryption_key))
    )
    await session.commit()

    resolver = make_resolver(engine, encryption_key)
    assert await resolver.resolve(make_principal(user, org), PROVIDER) is None


async def test_base_url_and_provider_extras_are_returned(
    session: AsyncSession, engine: AsyncEngine, encryption_key: str
) -> None:
    provider, org, user = await create_scope(session)
    session.add(
        credential(provider, CredentialScope.GLOBAL, encrypt("sk-global-0001", encryption_key))
    )
    await session.commit()

    creds = await make_resolver(engine, encryption_key).resolve(make_principal(user, org), PROVIDER)

    assert creds is not None
    assert creds.base_url == "https://api.openai.test/v1"
    assert creds.extras == {"provider_type": "openai", "provider_name": "openai"}


async def test_rotation_is_visible_after_invalidate(
    session: AsyncSession, engine: AsyncEngine, encryption_key: str
) -> None:
    provider, org, user = await create_scope(session)
    record = credential(provider, CredentialScope.GLOBAL, encrypt("sk-first-0001", encryption_key))
    session.add(record)
    await session.commit()

    resolver = make_resolver(engine, encryption_key)
    principal = make_principal(user, org)
    first = await resolver.resolve(principal, PROVIDER)
    assert first is not None and first.api_key == "sk-first-0001"

    record.ciphertext = encrypt("sk-second-0002", encryption_key)
    record.last4 = "0002"
    await session.commit()

    cached = await resolver.resolve(principal, PROVIDER)
    assert cached is not None and cached.api_key == "sk-first-0001"

    resolver.invalidate(PROVIDER)
    rotated = await resolver.resolve(principal, PROVIDER)
    assert rotated is not None and rotated.api_key == "sk-second-0002"


async def test_cache_expires_after_ttl(
    session: AsyncSession, engine: AsyncEngine, encryption_key: str
) -> None:
    provider, org, user = await create_scope(session)
    record = credential(provider, CredentialScope.GLOBAL, encrypt("sk-first-0001", encryption_key))
    session.add(record)
    await session.commit()

    current = [1_000.0]
    resolver = make_resolver(engine, encryption_key, cache_ttl_s=10.0, clock=lambda: current[0])
    principal = make_principal(user, org)
    first = await resolver.resolve(principal, PROVIDER)
    assert first is not None and first.api_key == "sk-first-0001"

    record.ciphertext = encrypt("sk-second-0002", encryption_key)
    await session.commit()
    current[0] += 11.0

    refreshed = await resolver.resolve(principal, PROVIDER)
    assert refreshed is not None and refreshed.api_key == "sk-second-0002"


async def test_plaintext_never_appears_in_repr(
    session: AsyncSession, engine: AsyncEngine, encryption_key: str
) -> None:
    provider, org, user = await create_scope(session)
    plaintext = "sk-super-secret-value-0001"
    session.add(credential(provider, CredentialScope.GLOBAL, encrypt(plaintext, encryption_key)))
    await session.commit()

    resolver = make_resolver(engine, encryption_key)
    creds = await resolver.resolve(make_principal(user, org), PROVIDER)
    assert creds is not None

    rendered = f"{creds!r} {creds!s} {resolver!r} {resolver!s}"
    assert plaintext not in rendered


async def test_seed_platform_credentials_is_idempotent(
    session: AsyncSession, encryption_key: str
) -> None:
    settings = Settings(
        master_encryption_key=encryption_key,
        admin_bootstrap_key="gw_test_bootstrap_key",
        openai_api_key="sk-openai-abcd1234",
        anthropic_api_key="sk-ant-efgh5678",
        gemini_api_key=None,
        _env_file=None,
    )

    assert await seed_platform_credentials(session, settings) == 2
    assert await seed_platform_credentials(session, settings) == 0

    rows = (
        await session.scalars(select(ProviderCredential).order_by(ProviderCredential.created_at))
    ).all()
    assert len(rows) == 2
    by_provider = {}
    for row in rows:
        provider = await session.get(Provider, row.provider_id)
        assert provider is not None
        by_provider[provider.name] = row
        assert row.owner_scope is CredentialScope.GLOBAL
        assert row.active is True
        assert decrypt(row.ciphertext, encryption_key) in {
            "sk-openai-abcd1234",
            "sk-ant-efgh5678",
        }
        assert "sk-" not in row.ciphertext

    assert by_provider["openai"].last4 == "1234"
    assert by_provider["anthropic"].last4 == "5678"


async def test_seed_from_settings_uses_a_new_session(
    session: AsyncSession, engine: AsyncEngine, encryption_key: str
) -> None:
    settings = Settings(
        master_encryption_key=encryption_key,
        admin_bootstrap_key="gw_test_bootstrap_key",
        openai_api_key="sk-openai-abcd1234",
        anthropic_api_key=None,
        gemini_api_key=None,
        _env_file=None,
    )
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)

    assert await seed_from_settings(factory, settings) == 1
    assert await seed_from_settings(factory, settings) == 0

    session.expire_all()
    count = len((await session.scalars(select(ProviderCredential))).all())
    assert count == 1


def test_resolver_satisfies_protocol() -> None:
    assert CredentialsService is DatabaseCredentialResolver
    assert issubclass(DatabaseCredentialResolver, CredentialResolver)
