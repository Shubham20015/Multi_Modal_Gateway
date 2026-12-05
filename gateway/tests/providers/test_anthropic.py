"""Anthropic adapter tests (GW-102)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
import respx

from app.providers.anthropic import AnthropicProvider
from app.providers.base import Credentials
from app.providers.errors import (
    AuthError,
    BadRequestError,
    ProviderTimeoutError,
    RateLimitError,
    ServerError,
)
from app.providers.registry import get_provider_class
from app.schemas import (
    AudioPart,
    GenerationParams,
    ImageBase64Part,
    ImageUrlPart,
    Message,
    TextPart,
    UnifiedRequest,
)

BASE_URL = "https://api.anthropic.com/v1"
MESSAGES_URL = f"{BASE_URL}/messages"
MODELS_URL = f"{BASE_URL}/models"
MODEL = "claude-3-5-sonnet-20241022"
API_KEY = "sk-ant-super-secret-key"


def creds(**overrides: Any) -> Credentials:
    return Credentials(api_key=API_KEY, **overrides)


def make_request(
    messages: list[Message] | None = None,
    params: GenerationParams | None = None,
) -> UnifiedRequest:
    return UnifiedRequest(
        model=MODEL,
        messages=messages or [Message(role="user", content="Hello")],
        params=params or GenerationParams(),
    )


def completion_body(
    *,
    text: str = "Hi there",
    stop_reason: str | None = "end_turn",
    usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "id": "msg_123",
        "type": "message",
        "role": "assistant",
        "model": MODEL,
        "content": [{"type": "text", "text": text}],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": usage or {"input_tokens": 10, "output_tokens": 5},
    }


def sse(events: list[dict[str, Any]]) -> str:
    return "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)


def last_body(route: Any) -> dict[str, Any]:
    return json.loads(route.calls[0].request.content)


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient() as http_client:
        yield http_client


def test_registers_as_anthropic() -> None:
    assert get_provider_class("anthropic") is AnthropicProvider
    assert AnthropicProvider.name == "anthropic"


@respx.mock
async def test_complete_success(client: httpx.AsyncClient) -> None:
    route = respx.post(MESSAGES_URL).mock(return_value=httpx.Response(200, json=completion_body()))
    provider = AnthropicProvider(client)

    result = await provider.complete(make_request(), creds(), MODEL)

    assert route.called
    request = route.calls[0].request
    assert request.headers["x-api-key"] == API_KEY
    assert request.headers["anthropic-version"] == "2023-06-01"
    body = last_body(route)
    assert body["model"] == MODEL
    assert body["max_tokens"] == 1024
    assert result.output == [TextPart(text="Hi there")]
    assert result.usage.input_tokens == 10
    assert result.usage.output_tokens == 5
    assert result.usage.cached_input_tokens is None
    assert result.finish_reason == "stop"
    assert result.provider_response_id == "msg_123"


@respx.mock
async def test_params_and_explicit_max_tokens(client: httpx.AsyncClient) -> None:
    route = respx.post(MESSAGES_URL).mock(return_value=httpx.Response(200, json=completion_body()))
    params = GenerationParams(
        temperature=0.2,
        top_p=0.9,
        max_tokens=256,
        stop=["END"],
    )

    await AnthropicProvider(client).complete(make_request(params=params), creds(), MODEL)

    body = last_body(route)
    assert body["max_tokens"] == 256
    assert body["temperature"] == 0.2
    assert body["top_p"] == 0.9
    assert body["stop_sequences"] == ["END"]


@respx.mock
async def test_constructor_sets_default_max_tokens(
    client: httpx.AsyncClient,
) -> None:
    route = respx.post(MESSAGES_URL).mock(return_value=httpx.Response(200, json=completion_body()))

    await AnthropicProvider(client, default_max_tokens=512).complete(make_request(), creds(), MODEL)

    assert last_body(route)["max_tokens"] == 512


@respx.mock
async def test_system_message_moves_to_top_level(
    client: httpx.AsyncClient,
) -> None:
    route = respx.post(MESSAGES_URL).mock(return_value=httpx.Response(200, json=completion_body()))
    request = make_request(
        messages=[
            Message(role="system", content="You are helpful."),
            Message(role="user", content="Hello"),
        ]
    )

    await AnthropicProvider(client).complete(request, creds(), MODEL)

    body = last_body(route)
    assert body["system"] == "You are helpful."
    assert body["messages"] == [{"role": "user", "content": [{"type": "text", "text": "Hello"}]}]


@respx.mock
async def test_consecutive_same_role_messages_are_merged(
    client: httpx.AsyncClient,
) -> None:
    route = respx.post(MESSAGES_URL).mock(return_value=httpx.Response(200, json=completion_body()))
    request = make_request(
        messages=[
            Message(role="user", content="first"),
            Message(role="user", content="second"),
            Message(role="assistant", content="reply"),
            Message(role="user", content="third"),
        ]
    )

    await AnthropicProvider(client).complete(request, creds(), MODEL)

    messages = last_body(route)["messages"]
    assert [message["role"] for message in messages] == [
        "user",
        "assistant",
        "user",
    ]
    assert messages[0]["content"] == [
        {"type": "text", "text": "first"},
        {"type": "text", "text": "second"},
    ]
    assert messages[1]["content"] == [{"type": "text", "text": "reply"}]


@respx.mock
async def test_image_base64_becomes_image_block(
    client: httpx.AsyncClient,
) -> None:
    route = respx.post(MESSAGES_URL).mock(return_value=httpx.Response(200, json=completion_body()))
    request = make_request(
        messages=[
            Message(
                role="user",
                content=[
                    TextPart(text="What is this?"),
                    ImageBase64Part(media_type="image/png", data="aGVsbG8="),
                ],
            )
        ]
    )

    await AnthropicProvider(client).complete(request, creds(), MODEL)

    content = last_body(route)["messages"][0]["content"]
    assert content == [
        {"type": "text", "text": "What is this?"},
        {
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/png",
                "data": "aGVsbG8=",
            },
        },
    ]


@respx.mock
async def test_image_url_becomes_url_block(client: httpx.AsyncClient) -> None:
    route = respx.post(MESSAGES_URL).mock(return_value=httpx.Response(200, json=completion_body()))
    request = make_request(
        messages=[
            Message(
                role="user",
                content=[
                    TextPart(text="Describe it"),
                    ImageUrlPart(url="https://example.com/cat.png"),
                ],
            )
        ]
    )

    await AnthropicProvider(client).complete(request, creds(), MODEL)

    content = last_body(route)["messages"][0]["content"]
    assert content[1] == {
        "type": "image",
        "source": {"type": "url", "url": "https://example.com/cat.png"},
    }


@respx.mock
async def test_audio_part_is_rejected(client: httpx.AsyncClient) -> None:
    route = respx.post(MESSAGES_URL).mock(return_value=httpx.Response(200, json=completion_body()))
    request = make_request(
        messages=[
            Message(
                role="user",
                content=[
                    TextPart(text="transcribe"),
                    AudioPart(media_type="audio/wav", data="UklGRg=="),
                ],
            )
        ]
    )

    with pytest.raises(BadRequestError, match="audio"):
        await AnthropicProvider(client).complete(request, creds(), MODEL)

    assert not route.called


@respx.mock
async def test_usage_includes_cache_tokens(client: httpx.AsyncClient) -> None:
    respx.post(MESSAGES_URL).mock(
        return_value=httpx.Response(
            200,
            json=completion_body(
                usage={
                    "input_tokens": 10,
                    "cache_read_input_tokens": 3,
                    "cache_creation_input_tokens": 2,
                    "output_tokens": 5,
                }
            ),
        )
    )

    result = await AnthropicProvider(client).complete(make_request(), creds(), MODEL)

    assert result.usage.input_tokens == 15
    assert result.usage.output_tokens == 5
    assert result.usage.cached_input_tokens == 5


@pytest.mark.parametrize(
    ("stop_reason", "expected"),
    [
        ("end_turn", "stop"),
        ("stop_sequence", "stop"),
        ("max_tokens", "length"),
        ("tool_use", "tool_calls"),
        ("refusal", "content_filter"),
    ],
)
@respx.mock
async def test_stop_reason_mapping(
    client: httpx.AsyncClient,
    stop_reason: str,
    expected: str,
) -> None:
    respx.post(MESSAGES_URL).mock(
        return_value=httpx.Response(200, json=completion_body(stop_reason=stop_reason))
    )

    result = await AnthropicProvider(client).complete(make_request(), creds(), MODEL)

    assert result.finish_reason == expected


@respx.mock
async def test_auth_error(client: httpx.AsyncClient) -> None:
    respx.post(MESSAGES_URL).mock(
        return_value=httpx.Response(401, json={"error": {"type": "authentication_error"}})
    )

    with pytest.raises(AuthError) as excinfo:
        await AnthropicProvider(client).complete(make_request(), creds(), MODEL)

    assert excinfo.value.provider == "anthropic"
    assert excinfo.value.status_code == 401


@respx.mock
async def test_rate_limit_honours_retry_after(
    client: httpx.AsyncClient,
) -> None:
    respx.post(MESSAGES_URL).mock(
        return_value=httpx.Response(429, text="slow down", headers={"retry-after": "2.5"})
    )

    with pytest.raises(RateLimitError) as excinfo:
        await AnthropicProvider(client).complete(make_request(), creds(), MODEL)

    assert excinfo.value.retry_after == 2.5
    assert excinfo.value.retryable is True


@respx.mock
async def test_server_error(client: httpx.AsyncClient) -> None:
    respx.post(MESSAGES_URL).mock(return_value=httpx.Response(500, text="boom"))

    with pytest.raises(ServerError) as excinfo:
        await AnthropicProvider(client).complete(make_request(), creds(), MODEL)

    assert excinfo.value.provider == "anthropic"
    assert excinfo.value.status_code == 500


@respx.mock
async def test_timeout_maps_to_provider_timeout(
    client: httpx.AsyncClient,
) -> None:
    respx.post(MESSAGES_URL).mock(
        side_effect=httpx.ReadTimeout("timed out", request=httpx.Request("POST", MESSAGES_URL))
    )

    with pytest.raises(ProviderTimeoutError):
        await AnthropicProvider(client).complete(make_request(), creds(), MODEL)


@respx.mock
async def test_stream_emits_text_and_final_usage(
    client: httpx.AsyncClient,
) -> None:
    events: list[dict[str, Any]] = [
        {
            "type": "message_start",
            "message": {
                "id": "msg_stream",
                "type": "message",
                "role": "assistant",
                "model": MODEL,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {
                    "input_tokens": 10,
                    "cache_read_input_tokens": 3,
                    "output_tokens": 1,
                },
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "Hello"},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": " world"},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 15},
        },
        {"type": "message_stop"},
    ]
    route = respx.post(MESSAGES_URL).mock(
        return_value=httpx.Response(
            200,
            text=sse(events),
            headers={"content-type": "text/event-stream"},
        )
    )

    chunks = [
        chunk async for chunk in AnthropicProvider(client).stream(make_request(), creds(), MODEL)
    ]

    assert route.called
    assert last_body(route)["stream"] is True
    text = "".join(
        part.text for chunk in chunks for part in chunk.delta if isinstance(part, TextPart)
    )
    assert text == "Hello world"

    final = chunks[-1]
    assert final.id == "msg_stream"
    assert final.finish_reason == "stop"
    assert final.usage is not None
    assert final.usage.input_tokens == 13
    assert final.usage.output_tokens == 15
    assert final.usage.cached_input_tokens == 3
    assert all(chunk.provider == "anthropic" for chunk in chunks)


@respx.mock
async def test_stream_error_event_maps_to_taxonomy(
    client: httpx.AsyncClient,
) -> None:
    events: list[dict[str, Any]] = [
        {
            "type": "error",
            "error": {
                "type": "overloaded_error",
                "message": "Overloaded",
            },
        }
    ]
    respx.post(MESSAGES_URL).mock(
        return_value=httpx.Response(
            200,
            text=sse(events),
            headers={"content-type": "text/event-stream"},
        )
    )

    with pytest.raises(ServerError):
        [chunk async for chunk in AnthropicProvider(client).stream(make_request(), creds(), MODEL)]


@respx.mock
async def test_validate_credentials_success(client: httpx.AsyncClient) -> None:
    route = respx.get(MODELS_URL).mock(return_value=httpx.Response(200, json={"data": []}))

    assert await AnthropicProvider(client).validate_credentials(creds()) is True
    assert route.calls[0].request.headers["x-api-key"] == API_KEY


@respx.mock
async def test_validate_credentials_auth_failure(
    client: httpx.AsyncClient,
) -> None:
    respx.get(MODELS_URL).mock(return_value=httpx.Response(401, text="bad key"))

    assert await AnthropicProvider(client).validate_credentials(creds()) is False


@respx.mock
async def test_validate_credentials_server_error_raises(
    client: httpx.AsyncClient,
) -> None:
    respx.get(MODELS_URL).mock(return_value=httpx.Response(500, text="boom"))

    with pytest.raises(ServerError):
        await AnthropicProvider(client).validate_credentials(creds())


@respx.mock
async def test_api_key_never_leaks_in_errors(client: httpx.AsyncClient) -> None:
    respx.post(MESSAGES_URL).mock(
        return_value=httpx.Response(401, text=f"invalid x-api-key: {API_KEY}")
    )

    with pytest.raises(AuthError) as excinfo:
        await AnthropicProvider(client).complete(make_request(), creds(), MODEL)

    message = str(excinfo.value)
    assert API_KEY not in message
    assert API_KEY not in repr(excinfo.value)
    assert excinfo.value.detail is not None
    assert API_KEY not in excinfo.value.detail
    assert "***" in excinfo.value.detail
