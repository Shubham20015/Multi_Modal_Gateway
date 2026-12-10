"""Database-backed provider credential resolution (GW-204).

The resolver implements the :class:`~app.core.interfaces.CredentialResolver`
protocol with the precedence documented in the architecture plan: a user's own
key wins over the organisation key, which wins over the platform (global) key.
Decrypted credentials are cached for a short time so the hot path does not pay
for a database round-trip and a Fernet decryption on every request.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Final

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.core.crypto import decrypt, encrypt
from app.core.interfaces import CredentialResolver, Principal
from app.db.models import CredentialScope, Provider, ProviderCredential
from app.providers.base import Credentials

__all__ = [
    "CredentialsService",
    "DatabaseCredentialResolver",
    "PROVIDER_ENV_KEYS",
    "seed_from_settings",
    "seed_platform_credentials",
]

EncryptionKeys = str | Sequence[str]

# Provider name -> settings attribute holding its platform API key.
PROVIDER_ENV_KEYS: Final[tuple[tuple[str, str], ...]] = (
    ("openai", "openai_api_key"),
    ("anthropic", "anthropic_api_key"),
    ("gemini", "gemini_api_key"),
)

_GLOBAL_OWNER: Final[str] = ""


@dataclass(slots=True)
class _CacheEntry:
    """One cached lookup result, including negative (missing key) results."""

    expires_at: float
    credentials: Credentials | None


def _parse_uuid(value: str | None) -> uuid.UUID | None:
    """Return the UUID for ``value`` or ``None`` when it is absent/invalid."""
    if not value:
        return None
    try:
        return uuid.UUID(value)
    except (AttributeError, TypeError, ValueError):
        return None


class DatabaseCredentialResolver(CredentialResolver):
    """Resolve encrypted provider credentials from Postgres.

    ``encryption_keys`` is either a comma-separated string or a sequence of
    Fernet keys; decryption tries every key so master-key rotation keeps old
    records readable.
    """

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        encryption_keys: EncryptionKeys,
        *,
        cache_ttl_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if cache_ttl_s < 0:
            raise ValueError("cache_ttl_s must be non-negative")
        self._session_factory = session_factory
        self._encryption_keys = encryption_keys
        self._cache_ttl_s = cache_ttl_s
        self._clock = clock
        self._cache: dict[tuple[str, str, str], _CacheEntry] = {}

    def __repr__(self) -> str:
        """A safe representation: never expose encryption keys or plaintext."""
        return f"{type(self).__name__}(cache_ttl_s={self._cache_ttl_s!r})"

    async def resolve(self, principal: Principal, provider: str) -> Credentials | None:
        """Return credentials for ``provider`` using user > org > global order.

        Returns ``None`` when the provider is unknown or disabled, or when no
        active, unexpired credential exists at any scope.
        """
        self._purge_expired(self._clock())
        async with self._session_factory() as session:
            provider_record = await session.scalar(
                select(Provider).where(Provider.name == provider)
            )
            if provider_record is None or not provider_record.enabled:
                return None

            now = datetime.now(UTC)
            scopes: list[tuple[str, str]] = []
            user_id = _parse_uuid(principal.user_id)
            if user_id is not None:
                scopes.append((CredentialScope.USER.value, str(user_id)))
            org_id = _parse_uuid(principal.org_id)
            if org_id is not None:
                scopes.append((CredentialScope.ORG.value, str(org_id)))
            scopes.append((CredentialScope.GLOBAL.value, _GLOBAL_OWNER))

            for scope, owner_id in scopes:
                credentials = await self._resolve_scope(
                    session,
                    provider_record,
                    scope=scope,
                    owner_id=owner_id,
                    now=now,
                )
                if credentials is not None:
                    return credentials
            return None

    def invalidate(self, provider: str | None = None) -> None:
        """Drop cached credentials for ``provider`` or for every provider."""
        if provider is None:
            self._cache.clear()
            return
        for key in [key for key in self._cache if key[0] == provider]:
            del self._cache[key]

    async def _resolve_scope(
        self,
        session: AsyncSession,
        provider: Provider,
        *,
        scope: str,
        owner_id: str,
        now: datetime,
    ) -> Credentials | None:
        """Resolve one scope, consulting and populating the short-lived cache."""
        cache_key = (provider.name, scope, owner_id)
        clock_now = self._clock()
        entry = self._cache.get(cache_key)
        if entry is not None:
            if entry.expires_at > clock_now:
                return entry.credentials
            # Do not keep decrypted material past its TTL.
            del self._cache[cache_key]

        credentials = await self._fetch_credential(
            session,
            provider,
            scope=scope,
            owner_id=owner_id,
            now=now,
        )
        self._cache[cache_key] = _CacheEntry(
            expires_at=clock_now + self._cache_ttl_s,
            credentials=credentials,
        )
        return credentials

    def _purge_expired(self, now: float) -> None:
        """Drop entries whose TTL elapsed so plaintext is not kept in memory."""
        for key in [key for key, entry in self._cache.items() if entry.expires_at <= now]:
            del self._cache[key]

    async def _fetch_credential(
        self,
        session: AsyncSession,
        provider: Provider,
        *,
        scope: str,
        owner_id: str,
        now: datetime,
    ) -> Credentials | None:
        """Query the newest usable credential for one scope and decrypt it."""
        statement = select(ProviderCredential).where(
            ProviderCredential.provider_id == provider.id,
            ProviderCredential.owner_scope == CredentialScope(scope),
            ProviderCredential.active.is_(True),
            or_(
                ProviderCredential.expires_at.is_(None),
                ProviderCredential.expires_at > now,
            ),
        )
        if scope == CredentialScope.USER.value:
            owner_uuid = _parse_uuid(owner_id)
            if owner_uuid is None:
                return None
            statement = statement.where(ProviderCredential.user_id == owner_uuid)
        elif scope == CredentialScope.ORG.value:
            owner_uuid = _parse_uuid(owner_id)
            if owner_uuid is None:
                return None
            statement = statement.where(ProviderCredential.org_id == owner_uuid)
        else:
            statement = statement.where(
                ProviderCredential.org_id.is_(None),
                ProviderCredential.user_id.is_(None),
            )

        statement = statement.order_by(
            ProviderCredential.created_at.desc(),
            ProviderCredential.id.desc(),
        ).limit(1)
        record = await session.scalar(statement)
        if record is None:
            return None

        return Credentials(
            api_key=decrypt(record.ciphertext, self._encryption_keys),
            base_url=provider.base_url,
            extras={
                "provider_type": provider.type,
                "provider_name": provider.name,
            },
        )


# ``CredentialsService`` reads better at wiring sites; both names are identical.
CredentialsService = DatabaseCredentialResolver


async def seed_platform_credentials(session: AsyncSession, settings: Settings) -> int:
    """Seed encrypted global credentials from the environment.

    Providers are created on demand for every configured API key. A provider
    that already has an active global credential is left untouched, so running
    this at every startup is a no-op after the first successful seed.

    Returns the number of credentials inserted.
    """
    encryption_keys = settings.master_encryption_key.get_secret_value()
    created = 0

    for provider_name, settings_attr in PROVIDER_ENV_KEYS:
        secret = getattr(settings, settings_attr)
        if secret is None:
            continue
        plaintext = secret.get_secret_value()
        if len(plaintext) < 4:
            raise ValueError(
                f"{settings_attr.upper()} must be at least 4 characters to derive last4"
            )

        provider = await session.scalar(select(Provider).where(Provider.name == provider_name))
        if provider is None:
            provider = Provider(name=provider_name, type=provider_name, enabled=True)
            session.add(provider)
            await session.flush()

        existing = await session.scalar(
            select(ProviderCredential).where(
                ProviderCredential.provider_id == provider.id,
                ProviderCredential.owner_scope == CredentialScope.GLOBAL,
                ProviderCredential.active.is_(True),
            )
        )
        if existing is not None:
            continue

        session.add(
            ProviderCredential(
                provider_id=provider.id,
                owner_scope=CredentialScope.GLOBAL,
                ciphertext=encrypt(plaintext, encryption_keys),
                last4=plaintext[-4:],
                active=True,
            )
        )
        created += 1

    await session.commit()
    return created


async def seed_from_settings(
    session_factory: async_sessionmaker[AsyncSession],
    settings: Settings,
) -> int:
    """Seed platform credentials using a fresh session from ``session_factory``."""
    async with session_factory() as session:
        return await seed_platform_credentials(session, settings)
