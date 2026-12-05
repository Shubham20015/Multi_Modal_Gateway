"""The adapter contract every provider implementation must satisfy (GW-110).

The same module runs against :class:`FakeProvider` and every real adapter. Real
adapters are exercised over their actual HTTP/SSE wire format with ``respx``,
so translation bugs are caught without network access.

Adding an adapter: implement ``AdapterHarness`` (or subclass an existing one)
and append the class to ``HARNESS_FACTORIES`` in ``tests/contract/adapters.py``.
"""

from __future__ import annotations

import httpx
import pytest
import respx

from app.providers.base import ProviderResult
from app.providers.errors import (
    AuthError,
    ProviderError,
    ProviderTimeoutError,
    RateLimitError,
    ServerError,
)
from app.schemas import (
    ImageBase64Part,
    Message,
    TextPart,
    UnifiedRequest,
    Usage,
)
from tests.contract.adapters import RETRY_AFTER_S, AdapterHarness

ERROR_CASES = [
    pytest.param("auth", AuthError, 401, id="401-auth"),
    pytest.param("rate_limit", RateLimitError, 429, id="429-rate-limit"),
    pytest.param("server", ServerError, 500, id="500-server"),
    pytest.param("timeout", ProviderTimeoutError, None, id="timeout"),
]

LEAK_CASES = [
    pytest.param("auth", id="401"),
    pytest.param("rate_limit", id="429"),
    pytest.param("server", id="500"),
    pytest.param("timeout", id="timeout"),
]


def text_request(harness: AdapterHarness) -> UnifiedRequest:
    return UnifiedRequest(
        model=harness.model,
        messages=[Message(role="user", content="Describe the contract suite.")],
    )


def multi_turn_request(harness: AdapterHarness) -> UnifiedRequest:
    return UnifiedRequest(
        model=harness.model,
        messages=[
            Message(role="user", content="First turn."),
            Message(role="assistant", content="First answer."),
            Message(role="user", content="Second turn."),
        ],
    )


def system_request(harness: AdapterHarness) -> UnifiedRequest:
    return UnifiedRequest(
        model=harness.model,
        messages=[
            Message(role="system", content="You are the contract suite assistant."),
            Message(role="user", content="Hello."),
        ],
    )


def image_request(harness: AdapterHarness) -> UnifiedRequest:
    return UnifiedRequest(
        model=harness.model,
        messages=[
            Message(
                role="user",
                content=[
                    TextPart(text="Describe this image."),
                    ImageBase64Part(media_type="image/png", data="aGVsbG8="),
                ],
            )
        ],
    )


def response_text(result: ProviderResult) -> str:
    return "".join(part.text for part in result.output if isinstance(part, TextPart))


async def test_text_completion(
    harness: AdapterHarness,
    respx_router: respx.Router,
    http_client: httpx.AsyncClient,
) -> None:
    """A single user turn produces normalized text and a stop finish reason."""
    request = text_request(harness)
    provider = harness.arm_success(respx_router, http_client)

    result = await provider.complete(request, harness.credentials, harness.model)

    assert response_text(result) == harness.success_text
    assert result.finish_reason == "stop"
    assert result.provider_response_id
    assert result.latency_ms >= 0
    harness.verify_request(request)


async def test_multi_turn_conversation(
    harness: AdapterHarness,
    respx_router: respx.Router,
    http_client: httpx.AsyncClient,
) -> None:
    """Previous user/assistant turns are preserved on the wire."""
    request = multi_turn_request(harness)
    provider = harness.arm_success(respx_router, http_client)

    result = await provider.complete(request, harness.credentials, harness.model)

    assert response_text(result) == harness.success_text
    harness.verify_request(request)


async def test_system_prompt(
    harness: AdapterHarness,
    respx_router: respx.Router,
    http_client: httpx.AsyncClient,
) -> None:
    """System instructions are translated, not dropped or sent as user text."""
    request = system_request(harness)
    provider = harness.arm_success(respx_router, http_client)

    result = await provider.complete(request, harness.credentials, harness.model)

    assert response_text(result) == harness.success_text
    harness.verify_request(request)


async def test_image_input(
    harness: AdapterHarness,
    respx_router: respx.Router,
    http_client: httpx.AsyncClient,
) -> None:
    """Adapters that declare vision support accept an inline image part."""
    if not harness.supports_images:
        pytest.skip(f"{harness.slug} does not support image input")

    request = image_request(harness)
    provider = harness.arm_success(respx_router, http_client)

    result = await provider.complete(request, harness.credentials, harness.model)

    assert response_text(result) == harness.success_text
    harness.verify_request(request)


async def test_usage_is_always_present(
    harness: AdapterHarness,
    respx_router: respx.Router,
    http_client: httpx.AsyncClient,
) -> None:
    """A successful completion always reports input and output token counts."""
    provider = harness.arm_success(respx_router, http_client)

    result = await provider.complete(text_request(harness), harness.credentials, harness.model)

    assert isinstance(result.usage, Usage)
    assert result.usage.input_tokens == harness.success_input_tokens
    assert result.usage.output_tokens == harness.success_output_tokens
    assert result.usage.input_tokens > 0
    assert result.usage.output_tokens > 0


@pytest.mark.parametrize(("kind", "error_type", "expected_status"), ERROR_CASES)
async def test_error_mapping(
    harness: AdapterHarness,
    respx_router: respx.Router,
    http_client: httpx.AsyncClient,
    kind: str,
    error_type: type[ProviderError],
    expected_status: int | None,
) -> None:
    """401/429/500/timeout map onto the shared provider error taxonomy."""
    provider = harness.arm_error(respx_router, http_client, kind)

    with pytest.raises(error_type) as excinfo:
        await provider.complete(text_request(harness), harness.credentials, harness.model)

    error = excinfo.value
    assert error.provider == harness.provider_name
    assert error.retryable is (kind != "auth")
    if expected_status is not None:
        assert error.status_code == expected_status
    if kind == "rate_limit":
        assert error.retry_after == RETRY_AFTER_S


@pytest.mark.parametrize("kind", LEAK_CASES)
async def test_credentials_never_appear_in_exceptions(
    harness: AdapterHarness,
    respx_router: respx.Router,
    http_client: httpx.AsyncClient,
    kind: str,
) -> None:
    """The API key is never surfaced in a message, repr or provider detail."""
    provider = harness.arm_error(respx_router, http_client, kind)

    with pytest.raises(ProviderError) as excinfo:
        await provider.complete(text_request(harness), harness.credentials, harness.model)

    error = excinfo.value
    haystack = " ".join(
        [
            str(error),
            repr(error),
            str(error.message),
            str(error.detail or ""),
        ]
    )
    assert harness.secret not in haystack


async def test_stream_ends_with_usage(
    harness: AdapterHarness,
    respx_router: respx.Router,
    http_client: httpx.AsyncClient,
) -> None:
    """Streaming yields text deltas and closes with a usage-bearing chunk."""
    request = text_request(harness)
    provider = harness.arm_stream(respx_router, http_client)

    chunks = [chunk async for chunk in provider.stream(request, harness.credentials, harness.model)]

    assert chunks
    text = "".join(
        part.text for chunk in chunks for part in chunk.delta if isinstance(part, TextPart)
    )
    assert text == "".join(harness.stream_pieces)
    assert any(chunk.finish_reason == "stop" for chunk in chunks)

    final = chunks[-1]
    assert final.usage is not None
    assert final.usage.input_tokens == harness.stream_input_tokens
    assert final.usage.output_tokens == harness.stream_output_tokens

    assert all(chunk.provider == harness.provider_name for chunk in chunks)
    assert all(chunk.id for chunk in chunks)
    assert all(chunk.model_used == harness.model for chunk in chunks)
