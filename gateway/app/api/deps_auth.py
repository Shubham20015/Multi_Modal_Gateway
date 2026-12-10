"""Gateway API-key authentication and role checks (GW-207).

Clients authenticate with ``Authorization: Bearer gw_...``.  The visible key
prefix locates one database row and the stored hash is verified in constant
time.  Verification never compares or logs plaintext keys.

The bootstrap admin key from the environment is accepted only while no real
admin key exists; once an administrator creates one, the environment key stops
working.  ``last_used_at`` is refreshed in a background task so the auth
dependency never writes to the database on the request path.
"""

from __future__ import annotations

import asyncio
import hmac
from datetime import UTC, datetime
from typing import Annotated, Any
from uuid import UUID

from fastapi import Depends, Header, HTTPException, Request
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings, get_settings
from app.core.interfaces import Principal, Role
from app.core.security import verify_api_key
from app.db.models import GatewayApiKey, Org, User, UserRole
from app.db.seed import BOOTSTRAP_KEY_NAME, KEY_PREFIX_LENGTH
from app.db.seed import hash_api_key as legacy_hash_api_key
from app.db.session import get_session, get_session_factory
from app.observability.logging import get_logger
from app.schemas import ErrorResponse

__all__ = [
    "BOOTSTRAP_PRINCIPAL_ID",
    "get_principal",
    "require_admin",
    "require_user",
]

logger = get_logger(__name__)

BOOTSTRAP_PRINCIPAL_ID = "bootstrap-admin"

_background_tasks: set[asyncio.Task[None]] = set()


def _error_detail(code: str, message: str) -> dict[str, Any]:
    return ErrorResponse(code=code, message=message).model_dump(mode="json")


def _unauthorized(message: str = "Invalid or missing API key.") -> HTTPException:
    return HTTPException(
        status_code=401,
        detail=_error_detail("unauthorized", message),
        headers={"WWW-Authenticate": "Bearer"},
    )


def _forbidden(message: str = "Administrator role required.") -> HTTPException:
    return HTTPException(
        status_code=403,
        detail=_error_detail("forbidden", message),
    )


def _parse_bearer(authorization: str | None) -> str | None:
    """Return the bearer token, or ``None`` for a missing/malformed header."""
    if not authorization:
        return None

    scheme, separator, credentials = authorization.partition(" ")
    if separator != " " or scheme.lower() != "bearer":
        return None

    token = credentials.strip()
    if not token or len(token) < KEY_PREFIX_LENGTH:
        return None
    if any(character.isspace() for character in token):
        return None
    return token


def _verify_key(plaintext: str, stored_hash: str, secret: str) -> bool:
    """Verify every hash format the gateway has ever persisted."""
    if stored_hash.startswith("hmac-sha256$"):
        return verify_api_key(plaintext, stored_hash, secret)
    if stored_hash.startswith("sha256$"):
        return verify_api_key(plaintext, stored_hash)
    # Legacy rows written by app.db.seed use an unsalted SHA-256 hex digest.
    return hmac.compare_digest(legacy_hash_api_key(plaintext), stored_hash)


def _is_expired(expires_at: datetime | None, now: datetime) -> bool:
    if expires_at is None:
        return False
    if expires_at.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=UTC)
    return expires_at <= now


async def _non_bootstrap_admin_key_exists(session: AsyncSession) -> bool:
    statement = (
        select(GatewayApiKey.id)
        .join(User, GatewayApiKey.user_id == User.id)
        .where(
            User.role == UserRole.ADMIN,
            GatewayApiKey.name != BOOTSTRAP_KEY_NAME,
            GatewayApiKey.revoked.is_(False),
        )
        .limit(1)
    )
    return await session.scalar(statement) is not None


async def _bootstrap_principal(
    token: str,
    session: AsyncSession,
    settings: Settings,
) -> Principal | None:
    expected = settings.admin_bootstrap_key.get_secret_value()
    if not expected:
        return None
    if not hmac.compare_digest(token.encode("utf-8"), expected.encode("utf-8")):
        return None
    if await _non_bootstrap_admin_key_exists(session):
        return None
    return Principal(key_id=BOOTSTRAP_PRINCIPAL_ID, role="admin")


async def _touch_last_used(key_id: UUID) -> None:
    """Refresh ``last_used_at`` in its own session; failures are non-fatal."""
    try:
        factory = get_session_factory()
        async with factory() as session:
            await session.execute(
                update(GatewayApiKey)
                .where(GatewayApiKey.id == key_id)
                .values(last_used_at=func.now())
            )
            await session.commit()
    except Exception:
        logger.warning("gateway_api_key_touch_failed", key_id=str(key_id), exc_info=True)


def _schedule_last_used(key_id: UUID) -> None:
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:  # pragma: no cover - get_principal is async
        return

    task = loop.create_task(_touch_last_used(key_id))
    _background_tasks.add(task)
    task.add_done_callback(_background_tasks.discard)


async def get_principal(
    request: Request,
    authorization: Annotated[str | None, Header()] = None,
    session: AsyncSession = Depends(get_session),
    settings: Settings = Depends(get_settings),
) -> Principal:
    """Resolve the caller's :class:`Principal` or raise 401."""
    del request  # the dependency contract keeps Request for future tracing

    token = _parse_bearer(authorization)
    if token is None:
        raise _unauthorized()

    prefix = token[:KEY_PREFIX_LENGTH]
    key = await session.scalar(select(GatewayApiKey).where(GatewayApiKey.prefix == prefix))
    if key is None:
        bootstrap = await _bootstrap_principal(token, session, settings)
        if bootstrap is None:
            raise _unauthorized()
        return bootstrap

    secret = settings.master_encryption_key.get_secret_value()
    if not _verify_key(token, key.hashed_key, secret):
        raise _unauthorized()

    # The bootstrap key is a break-glass credential: once an administrator has
    # created a real admin key, the seeded bootstrap row stops authenticating.
    if key.name == BOOTSTRAP_KEY_NAME and await _non_bootstrap_admin_key_exists(session):
        raise _unauthorized()

    now = datetime.now(UTC)
    if key.revoked or _is_expired(key.expires_at, now):
        raise _unauthorized()

    user: User | None = None
    if key.user_id is not None:
        user = await session.get(User, key.user_id)
        if user is None or not user.is_active:
            raise _unauthorized()

    org_id = key.org_id if key.org_id is not None else (user.org_id if user else None)
    if org_id is not None:
        org = await session.get(Org, org_id)
        if org is not None and not org.is_active:
            raise _unauthorized()

    role: Role = "admin" if user is not None and user.role == UserRole.ADMIN else "user"
    allowed_models = frozenset(key.allowed_models) if key.allowed_models else None

    _schedule_last_used(key.id)

    return Principal(
        key_id=str(key.id),
        role=role,
        user_id=str(user.id) if user is not None else None,
        org_id=str(org_id) if org_id is not None else None,
        allowed_models=allowed_models,
        requests_per_minute=key.requests_per_minute,
        tokens_per_minute=key.tokens_per_minute,
        budget_usd=key.budget_usd,
    )


async def require_user(principal: Principal = Depends(get_principal)) -> Principal:
    """Require any authenticated caller."""
    return principal


async def require_admin(principal: Principal = Depends(get_principal)) -> Principal:
    """Require an administrator; authenticated non-admins get 403."""
    if principal.role != "admin":
        raise _forbidden()
    return principal
