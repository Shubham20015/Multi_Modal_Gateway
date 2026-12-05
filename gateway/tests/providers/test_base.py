"""Registry and fake-provider contract tests."""

from __future__ import annotations

import pytest

from app.core.interfaces import (
    CircuitBreaker,
    CredentialResolver,
    EventSink,
    LatencyStats,
    ModelRegistry,
    PricingTable,
)
from app.providers.base import Credentials, LLMProvider
from app.providers.errors import ProviderTimeoutError, RateLimitError
from app.providers.registry import (
    available_providers,
    get_provider_class,
    register_provider,
)
from app.schemas import Message, UnifiedRequest
from tests.fakes import (
    FakeCircuitBreaker,
    FakeCredentialResolver,
    FakeEventSink,
    FakeLatencyStats,
    FakeModelRegistry,
    FakePricingTable,
    FakeProvider,
    make_result,
)


def request() -> UnifiedRequest:
    return UnifiedRequest(model="fake-model", messages=[Message(role="user", content="hi")])


async def test_fake_provider_429_then_success() -> None:
    provider = FakeProvider(
        results=[RateLimitError("slow down", retry_after=1.0), make_result("done")]
    )

    with pytest.raises(RateLimitError):
        await provider.complete(request(), provider_creds(), "fake-model")

    result = await provider.complete(request(), provider_creds(), "fake-model")
    assert result.output[0].type == "text"
    assert len(provider.calls) == 2


async def test_fake_provider_timeout_then_success() -> None:
    provider = FakeProvider(
        results=[ProviderTimeoutError("timeout", provider="fake"), make_result("done")]
    )

    with pytest.raises(ProviderTimeoutError):
        await provider.complete(request(), provider_creds(), "fake-model")

    assert (await provider.complete(request(), provider_creds(), "fake-model")).finish_reason == (
        "stop"
    )


async def test_fake_provider_streams_chunks() -> None:
    provider = FakeProvider()
    chunks = [chunk async for chunk in provider.stream(request(), provider_creds(), "fake-model")]
    assert chunks and chunks[0].delta


async def test_fake_provider_validates_credentials() -> None:
    assert await FakeProvider().validate_credentials(provider_creds()) is True
    invalid = FakeProvider(credentials_valid=False)
    assert await invalid.validate_credentials(provider_creds()) is False


def test_fake_provider_is_an_llm_provider() -> None:
    assert isinstance(FakeProvider(), LLMProvider)


def test_every_protocol_has_a_conforming_fake() -> None:
    assert isinstance(FakeModelRegistry(), ModelRegistry)
    assert isinstance(FakePricingTable(), PricingTable)
    assert isinstance(FakeCredentialResolver(), CredentialResolver)
    assert isinstance(FakeCircuitBreaker(), CircuitBreaker)
    assert isinstance(FakeLatencyStats(), LatencyStats)
    assert isinstance(FakeEventSink(), EventSink)


def test_registry_round_trip() -> None:
    @register_provider("test-provider")
    class _Adapter(LLMProvider):
        async def complete(self, req, creds, model):  # type: ignore[no-untyped-def]
            raise NotImplementedError

        def stream(self, req, creds, model):  # type: ignore[no-untyped-def]
            raise NotImplementedError

        async def validate_credentials(self, creds):  # type: ignore[no-untyped-def]
            return True

    assert get_provider_class("test-provider") is _Adapter
    assert "test-provider" in available_providers()


def test_unknown_provider_type_raises_with_known_names() -> None:
    with pytest.raises(KeyError, match="unknown provider type"):
        get_provider_class("does-not-exist")


def provider_creds() -> Credentials:
    return Credentials(api_key="sk-test")
