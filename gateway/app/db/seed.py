"""Idempotent seed script for the bootstrap admin API key.

The plaintext key from ``ADMIN_BOOTSTRAP_KEY`` is hashed before it touches the
database. Re-running the script is a no-op once a key with the same prefix
exists.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.models import GatewayApiKey, User, UserRole
from app.db.session import create_engine, create_session_factory

BOOTSTRAP_ADMIN_EMAIL = "admin@bootstrap.local"
BOOTSTRAP_ADMIN_NAME = "Bootstrap Admin"
BOOTSTRAP_KEY_NAME = "bootstrap-admin"
KEY_PREFIX_LENGTH = 12


def hash_api_key(api_key: str) -> str:
    """Return the one-way digest persisted for a gateway API key."""
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


def key_prefix(api_key: str) -> str:
    """Return the visible, unique prefix stored alongside the hash."""
    return api_key[:KEY_PREFIX_LENGTH]


async def seed_bootstrap_admin(session: AsyncSession, admin_key: str) -> bool:
    """Create the bootstrap admin user and key if they are missing.

    Returns ``True`` when a key was inserted and ``False`` when one already
    existed.
    """
    prefix = key_prefix(admin_key)
    existing = await session.scalar(select(GatewayApiKey).where(GatewayApiKey.prefix == prefix))
    if existing is not None:
        return False

    admin = await session.scalar(select(User).where(User.email == BOOTSTRAP_ADMIN_EMAIL))
    if admin is None:
        admin = User(
            email=BOOTSTRAP_ADMIN_EMAIL,
            full_name=BOOTSTRAP_ADMIN_NAME,
            role=UserRole.ADMIN,
            is_active=True,
        )
        session.add(admin)
        await session.flush()

    session.add(
        GatewayApiKey(
            name=BOOTSTRAP_KEY_NAME,
            prefix=prefix,
            hashed_key=hash_api_key(admin_key),
            user_id=admin.id,
            revoked=False,
        )
    )
    await session.commit()
    return True


async def seed(database_url: str | None = None, admin_key: str | None = None) -> bool:
    """Run the seed against ``database_url`` using ``admin_key``."""
    resolved_key = admin_key or get_settings().admin_bootstrap_key.get_secret_value()
    engine = create_engine(database_url)
    factory = create_session_factory(engine)
    try:
        async with factory() as session:
            return await seed_bootstrap_admin(session, resolved_key)
    finally:
        await engine.dispose()


def main() -> None:
    """CLI entry point: ``python -m app.db.seed``."""
    parser = argparse.ArgumentParser(description="Seed the bootstrap admin API key.")
    parser.add_argument("--database-url", default=None, help="Override DATABASE_URL.")
    parser.add_argument("--admin-key", default=None, help="Override ADMIN_BOOTSTRAP_KEY.")
    args = parser.parse_args()

    created = asyncio.run(seed(args.database_url, args.admin_key))
    print("Created bootstrap admin key." if created else "Bootstrap admin key already exists.")


if __name__ == "__main__":
    main()
