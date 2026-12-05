"""Tests for the OpenAI adapter (GW-101)."""

from __future__ import annotations

import json
import logging

import httpx
import pytest
import respx

from app.providers.base import Credentials
from app.providers.errors import (
    AuthError,
    ProviderTimeoutError,
    RateLimitError,
    ServerError,
)
from app.providers.openai import OpenAIProvider
from app.providers.registry import get_provider_class
from app.schemas import (
    GenerationParams,
    ImageBase64Part,
    ImageUrlPart,
    Message,
    TextPart,
    UnifiedRequest,
)

BASE_URL = "https://api.openai.com/v1"
CHAT_URL = f"{BASE_URL}/chat/completions"
MODELS_URL = f"{BASE_URL}/models"
API_KEY = "sk-test-secret-key-123"


def creds(base_url: str | None = None) -> Credentials:
    return Credentials(api_key=API_KEY, base_url=base_url)


def user_request(text: str = "hi") -> UnifiedRequest:
    return UnifiedRequest(
        model="gpt-4o-mini",
        messages=[Message(role="user", content=text)],
    )


def completion_payload(
    content: str = "Hello there!",
    *,
    finish_reason: str = "stop",
    response_id: str = "chatcmpl-1",
) -> dict[str, object]:
    return {
        "id": response_id,
        "object": "chat.completion",
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 3,
            "total_tokens": 13,
            "prompt_tokens_details": {"cached_tokens": 4},
            "completion_tokens_details": {"reasoning_tokens": 1},
        },
    }


def sse_body(events: list[dict[str, object]]) -> str:
    return "".join(f"data: {json.dumps(event)}\n\n" for event in events)


def test_provider_is_registered() -> None:
    assert get_provider_class("openai") is OpenAIProvider


async def test_complete_success() -> None:
    with respx.mock() as router:
        route = router.post(CHAT_URL).mock(
            return_value=httpx.Response(200, json=completion_payload())
        )
        async with httpx.AsyncClient() as client:
            result = await OpenAIProvider(client).complete(user_request(), creds(), "gpt-4o-mini")

    assert result.provider_response_id == "chatcmpl-1"
    assert result.finish_reason == "stop"
    assert result.output == [TextPart(text="Hello there!")]
    assert result.usage.input_tokens == 10
    assert result.usage.output_tokens == 3
    assert result.usage.cached_input_tokens == 4
    assert result.usage.reasoning_tokens == 1
    assert result.latency_ms >= 0

    sent = json.loads(route.calls[0].request.content)
    assert sent == {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "hi"}],
    }
    assert route.calls[0].request.headers["authorization"] == f"Bearer {API_KEY}"


async def test_complete_translates_multimodal_messages_and_params() -> None:
    request = UnifiedRequest(
        model="gpt-4o-mini",
        messages=[
            Message(role="system", content="Be terse."),
            Message(
                role="user",
                content=[
                    TextPart(text="Describe these."),
                    ImageUrlPart(url="https://example.com/cat.png", detail="high"),
                    ImageBase64Part(media_type="image/png", data="AAAA"),
                ],
            ),
            Message(role="tool", content="tool result"),
        ],
        params=GenerationParams(
            max_tokens=128,
            temperature=0.5,
            top_p=0.9,
            stop=["\n\n"],
            seed=7,
            response_format="json",
        ),
    )

    with respx.mock() as router:
        route = router.post(CHAT_URL).mock(
            return_value=httpx.Response(200, json=completion_payload("ok"))
        )
        async with httpx.AsyncClient() as client:
            await OpenAIProvider(client).complete(request, creds(), "gpt-4o-mini")

    sent = json.loads(route.calls[0].request.content)
    assert sent["messages"] == [
        {"role": "system", "content": "Be terse."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe these."},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "https://example.com/cat.png",
                        "detail": "high",
                    },
                },
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,AAAA"},
                },
            ],
        },
        {"role": "tool", "content": "tool result"},
    ]
    assert sent["max_tokens"] == 128
    assert sent["temperature"] == 0.5
    assert sent["top_p"] == 0.9
    assert sent["stop"] == ["\n\n"]
    assert sent["seed"] == 7
    assert sent["response_format"] == {"type": "json_object"}
    assert "stream" not in sent


async def test_complete_maps_429_with_retry_after() -> None:
    with respx.mock() as router:
        router.post(CHAT_URL).mock(
            return_value=httpx.Response(
                429,
                headers={"Retry-After": "2.5"},
                json={"error": {"message": "rate limited"}},
            )
        )
        async with httpx.AsyncClient() as client:
            with pytest.raises(RateLimitError) as exc_info:
                await OpenAIProvider(client).complete(user_request(), creds(), "gpt-4o-mini")

    error = exc_info.value
    assert error.retry_after == 2.5
    assert error.retryable is True
    assert API_KEY not in str(error)


async def test_complete_maps_401_to_auth_error() -> None:
    with respx.mock() as router:
        router.post(CHAT_URL).mock(
            return_value=httpx.Response(401, json={"error": {"message": "invalid api key"}})
        )
        async with httpx.AsyncClient() as client:
            with pytest.raises(AuthError) as exc_info:
                await OpenAIProvider(client).complete(user_request(), creds(), "gpt-4o-mini")

    assert exc_info.value.retryable is False
    assert API_KEY not in str(exc_info.value)


async def test_complete_maps_500_to_server_error() -> None:
    with respx.mock() as router:
        router.post(CHAT_URL).mock(
            return_value=httpx.Response(500, json={"error": {"message": "upstream exploded"}})
        )
        async with httpx.AsyncClient() as client:
            with pytest.raises(ServerError) as exc_info:
                await OpenAIProvider(client).complete(user_request(), creds(), "gpt-4o-mini")

    assert exc_info.value.retryable is True
    assert exc_info.value.status_code == 500


async def test_complete_maps_timeout() -> None:
    with respx.mock() as router:
        router.post(CHAT_URL).mock(side_effect=httpx.ReadTimeout("timed out"))
        async with httpx.AsyncClient() as client:
            with pytest.raises(ProviderTimeoutError) as exc_info:
                await OpenAIProvider(client).complete(user_request(), creds(), "gpt-4o-mini")

    assert exc_info.value.retryable is True
    assert API_KEY not in str(exc_info.value)


async def test_api_key_never_leaks_into_errors_or_logs(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    with respx.mock() as router:
        router.post(CHAT_URL).mock(
            return_value=httpx.Response(401, json={"error": {"message": "invalid api key"}})
        )
        async with httpx.AsyncClient() as client:
            with pytest.raises(AuthError) as exc_info:
                await OpenAIProvider(client).complete(user_request(), creds(), "gpt-4o-mini")

    assert API_KEY not in str(exc_info.value)
    assert API_KEY not in caplog.text


async def test_stream_yields_deltas_and_final_usage() -> None:
    events: list[dict[str, object]] = [
        {
            "id": "chatcmpl-stream",
            "model": "gpt-4o-mini",
            "choices": [{"index": 0, "delta": {"content": "Hel"}, "finish_reason": None}],
        },
        {
            "id": "chatcmpl-stream",
            "model": "gpt-4o-mini",
            "choices": [{"index": 0, "delta": {"content": "lo"}, "finish_reason": None}],
        },
        {
            "id": "chatcmpl-stream",
            "model": "gpt-4o-mini",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        },
        {
            "id": "chatcmpl-stream",
            "model": "gpt-4o-mini",
            "choices": [],
            "usage": {
                "prompt_tokens": 5,
                "completion_tokens": 2,
                "total_tokens": 7,
            },
        },
    ]
    body = sse_body(events) + "data: [DONE]\n\n"

    with respx.mock() as router:
        route = router.post(CHAT_URL).mock(
            return_value=httpx.Response(
                200, text=body, headers={"content-type": "text/event-stream"}
            )
        )
        async with httpx.AsyncClient() as client:
            chunks = [
                chunk
                async for chunk in OpenAIProvider(client).stream(
                    user_request(), creds(), "gpt-4o-mini"
                )
            ]

    assert "".join(chunk.delta[0].text for chunk in chunks if chunk.delta) == "Hello"
    assert any(chunk.finish_reason == "stop" for chunk in chunks)
    final = chunks[-1]
    assert final.usage is not None
    assert final.usage.input_tokens == 5
    assert final.usage.output_tokens == 2
    assert final.id == "chatcmpl-stream"
    assert final.model_used == "gpt-4o-mini"

    sent = json.loads(route.calls[0].request.content)
    assert sent["stream"] is True
    assert sent["stream_options"] == {"include_usage": True}


async def test_validate_credentials_returns_true_on_200() -> None:
    with respx.mock() as router:
        route = router.get(MODELS_URL).mock(return_value=httpx.Response(200, json={"data": []}))
        async with httpx.AsyncClient() as client:
            assert await OpenAIProvider(client).validate_credentials(creds()) is True

    assert route.calls[0].request.headers["authorization"] == f"Bearer {API_KEY}"


async def test_validate_credentials_returns_false_on_auth_error() -> None:
    with respx.mock() as router:
        router.get(MODELS_URL).mock(return_value=httpx.Response(401))
        async with httpx.AsyncClient() as client:
            assert await OpenAIProvider(client).validate_credentials(creds()) is False


async def test_base_url_override_is_used() -> None:
    custom = "https://proxy.example/v1"
    with respx.mock() as router:
        route = router.post(f"{custom}/chat/completions").mock(
            return_value=httpx.Response(200, json=completion_payload("proxied"))
        )
        async with httpx.AsyncClient() as client:
            result = await OpenAIProvider(client).complete(
                user_request(), creds(base_url=f"{custom}/"), "gpt-4o-mini"
            )

    assert route.called
    assert result.output == [TextPart(text="proxied")]
