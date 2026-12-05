"""Mapping from provider type strings to adapter classes."""

from __future__ import annotations

from collections.abc import Callable

import httpx

from app.providers.base import LLMProvider

ProviderFactory = Callable[[httpx.AsyncClient], LLMProvider]

_REGISTRY: dict[str, type[LLMProvider]] = {}


def register_provider(name: str) -> Callable[[type[LLMProvider]], type[LLMProvider]]:
    """Class decorator that registers an adapter under ``name``."""

    def decorator(cls: type[LLMProvider]) -> type[LLMProvider]:
        existing = _REGISTRY.get(name)
        if existing is not None and existing is not cls:
            raise ValueError(f"provider type already registered: {name}")
        cls.name = name
        _REGISTRY[name] = cls
        return cls

    return decorator


def get_provider_class(name: str) -> type[LLMProvider]:
    """Return the adapter class for ``name``; raise ``KeyError`` when unknown."""
    try:
        return _REGISTRY[name]
    except KeyError as exc:
        known = ", ".join(sorted(_REGISTRY)) or "none"
        raise KeyError(f"unknown provider type {name!r} (known: {known})") from exc


def create_provider(name: str, client: httpx.AsyncClient) -> LLMProvider:
    """Instantiate the adapter registered under ``name``."""
    return get_provider_class(name)(client)


def available_providers() -> list[str]:
    """Return the registered provider type strings."""
    return sorted(_REGISTRY)


_BUILTINS_LOADED = False


def load_builtin_providers() -> None:
    """Import the built-in adapters so they register themselves.

    Importing is a side effect; calling this from the application lifespan
    keeps the registry populated without requiring every caller to remember
    the imports.
    """
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    from app.providers import (  # noqa: F401  (registration side effects)
        anthropic,
        gemini,
        openai,
        openai_compatible,
    )

    _BUILTINS_LOADED = True
