"""Fixtures for the adapter contract suite (GW-110)."""

from __future__ import annotations

from collections.abc import AsyncIterator

import httpx
import pytest

from tests.contract.adapters import HARNESS_FACTORIES, AdapterHarness


@pytest.fixture(
    params=HARNESS_FACTORIES,
    ids=[harness.slug for harness in HARNESS_FACTORIES],
)
def harness(request: pytest.FixtureRequest) -> AdapterHarness:
    """Instantiate each harness in the registry for every contract test."""
    factory: type[AdapterHarness] = request.param
    return factory()


@pytest.fixture
async def http_client() -> AsyncIterator[httpx.AsyncClient]:
    """A plain HTTP client whose transport is patched by ``respx_router``."""
    async with httpx.AsyncClient() as client:
        yield client
