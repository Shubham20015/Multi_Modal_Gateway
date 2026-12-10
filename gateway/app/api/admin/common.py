"""Admin API helpers shared by the per-resource routers."""

from __future__ import annotations

from typing import Any

from fastapi import Request

from app.observability.logging import get_logger

__all__ = ["audit", "refresh_pricing", "refresh_registry"]

audit_logger = get_logger("audit")


def audit(event: str, *, actor: str, **fields: Any) -> None:
    """Write an audit log line without secret material.

    The current schema has no dedicated audit table; structured logs are the
    audit trail until one lands. Callers must pass only identifiers and
    non-secret metadata.
    """
    audit_logger.info(event, actor=actor, **fields)


async def refresh_registry(request: Request) -> None:
    """Invalidate and immediately reload the registry after an admin write."""
    registry = getattr(request.app.state, "model_registry", None)
    if registry is None:
        return
    registry.invalidate()
    ensure_loaded = getattr(registry, "ensure_loaded", None)
    if ensure_loaded is not None:
        await ensure_loaded()


async def refresh_pricing(request: Request) -> None:
    """Invalidate and immediately reload the pricing table after an admin write."""
    pricing = getattr(request.app.state, "pricing_table", None)
    if pricing is None:
        return
    pricing.invalidate()
    ensure_loaded = getattr(pricing, "ensure_loaded", None)
    if ensure_loaded is not None:
        await ensure_loaded()
