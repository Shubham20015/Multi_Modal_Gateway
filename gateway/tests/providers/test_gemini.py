"""Gemini adapter tests using respx (no network access)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any, cast

import httpx
import pytest
import respx

from app.providers.base import Credentials
from app.providers.errors import (
    AuthError,
    BadRequestError,
    ContentFilterError,
    ProviderError,
    ProviderTimeoutError,
    RateLimitError,
    ServerError,
)
from app.providers.gemini import DEFAULT_BASE_URL, GeminiProvider
from app.providers.registry import get_provider_class
from app.schemas import (
    AudioPart,
    GenerationParams,
    ImageBase64Part,
    ImageUrlPart,
    Message,
    TextPart,
    UnifiedRequest,
    Usage,
)

API_KEY = "gemini-secret-key-abcdef123456"
MODEL = "gemini-1.5-flash"
BASE = DEFAULT_BASE_URL
GENERATE_URL = f"{BASE}/models/{MODEL}:generateContent"
STREAM_URL = f"{BASE}/models/{MODEL}:streamGenerateContent?alt=sse"
MODELS_URL = f"{BASE}/models"


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient() as http_client:
        yield http_client


def creds(**overrides: Any) -> Credentials:
    values: dict[str, Any] = {"api_key": API_KEY}
    values.update(overrides)
    return Credentials(**values)


def request(
    messages: list[Message] | None = None,
    *,
    params: GenerationParams | None = None,
    model: str = MODEL,
) -> UnifiedRequest:
    return UnifiedRequest(
        model=model,
        messages=messages or [Message(role="user", content="hello")],
        params=params or GenerationParams(),
    )


def response_body(
    text: str = "Hello there",
    *,
    finish_reason: str = "STOP",
    usage: dict[str, int] | None = None,
    response_id: str = "resp-1",
) -> dict[str, Any]:
    return {
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": text}]},
                "finishReason": finish_reason,
            }
        ],
        "usageMetadata": usage
        or {
            "promptTokenCount": 12,
            "candidatesTokenCount": 5,
            "cachedContentTokenCount": 2,
            "thoughtsTokenCount": 1,
        },
        "responseId": response_id,
    }


def sent_body(route: respx.Route) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(route.calls[0].request.content))


async def test_complete_text_success(client: httpx.AsyncClient) -> None:
    with respx.mock() as router:
        route = router.post(GENERATE_URL).mock(
            return_value=httpx.Response(200, json=response_body())
        )
        result = await GeminiProvider(client).complete(request(), creds(), MODEL)

    assert result.output == [TextPart(text="Hello there")]
    assert result.usage == Usage(
        input_tokens=12,
        output_tokens=5,
        cached_input_tokens=2,
        reasoning_tokens=1,
    )
    assert result.finish_reason == "stop"
    assert result.provider_response_id == "resp-1"
    assert result.latency_ms >= 0
    assert sent_body(route)["contents"] == [{"role": "user", "parts": [{"text": "hello"}]}]


async def test_system_prompt_roles_and_generation_config(
    client: httpx.AsyncClient,
) -> None:
    messages = [
        Message(role="system", content="be concise"),
        Message(role="user", content="hi"),
        Message(role="assistant", content="hello"),
        Message(role="user", content="again"),
    ]
    params = GenerationParams(
        temperature=0.2,
        top_p=0.9,
        max_tokens=128,
        stop=["END"],
        seed=42,
        response_format="json",
    )
    with respx.mock() as router:
        route = router.post(GENERATE_URL).mock(
            return_value=httpx.Response(200, json=response_body())
        )
        await GeminiProvider(client).complete(request(messages, params=params), creds(), MODEL)

    body = sent_body(route)
    assert body["systemInstruction"] == {"parts": [{"text": "be concise"}]}
    assert [content["role"] for content in body["contents"]] == [
        "user",
        "model",
        "user",
    ]
    assert body["generationConfig"] == {
        "temperature": 0.2,
        "topP": 0.9,
        "maxOutputTokens": 128,
        "stopSequences": ["END"],
        "responseMimeType": "application/json",
        "seed": 42,
    }


async def test_base64_image_is_sent_as_inline_data(client: httpx.AsyncClient) -> None:
    messages = [
        Message(
            role="user",
            content=[
                TextPart(text="what is this?"),
                ImageBase64Part(media_type="image/png", data="aGVsbG8="),
            ],
        )
    ]
    with respx.mock() as router:
        route = router.post(GENERATE_URL).mock(
            return_value=httpx.Response(200, json=response_body())
        )
        await GeminiProvider(client).complete(request(messages), creds(), MODEL)

    parts = sent_body(route)["contents"][0]["parts"]
    assert parts[0] == {"text": "what is this?"}
    assert parts[1] == {"inlineData": {"mimeType": "image/png", "data": "aGVsbG8="}}


async def test_audio_is_sent_as_inline_data(client: httpx.AsyncClient) -> None:
    messages = [
        Message(
            role="user",
            content=[
                TextPart(text="transcribe"),
                AudioPart(media_type="audio/mpeg", data="SUQzBAAAAA=="),
            ],
        )
    ]
    with respx.mock() as router:
        route = router.post(GENERATE_URL).mock(
            return_value=httpx.Response(200, json=response_body())
        )
        await GeminiProvider(client).complete(request(messages), creds(), MODEL)

    parts = sent_body(route)["contents"][0]["parts"]
    assert parts[1] == {"inlineData": {"mimeType": "audio/mpeg", "data": "SUQzBAAAAA=="}}


async def test_remote_image_url_is_rejected(client: httpx.AsyncClient) -> None:
    messages = [
        Message(
            role="user",
            content=[ImageUrlPart(url="https://example.com/cat.png")],
        )
    ]
    with respx.mock():
        with pytest.raises(BadRequestError, match="image_base64"):
            await GeminiProvider(client).complete(request(messages), creds(), MODEL)


async def test_remote_audio_url_is_rejected(client: httpx.AsyncClient) -> None:
    messages = [
        Message(
            role="user",
            content=[AudioPart(media_type="audio/mpeg", url="https://example.com/a.mp3")],
        )
    ]
    with respx.mock():
        with pytest.raises(BadRequestError, match="inline audio"):
            await GeminiProvider(client).complete(request(messages), creds(), MODEL)


async def test_safety_blocked_prompt_raises_content_filter(
    client: httpx.AsyncClient,
) -> None:
    blocked = {
        "promptFeedback": {"blockReason": "SAFETY"},
        "usageMetadata": {"promptTokenCount": 3},
    }
    with respx.mock() as router:
        router.post(GENERATE_URL).mock(return_value=httpx.Response(200, json=blocked))
        with pytest.raises(ContentFilterError, match="SAFETY") as excinfo:
            await GeminiProvider(client).complete(request(), creds(), MODEL)

    assert API_KEY not in str(excinfo.value)


@pytest.mark.parametrize(
    ("raw_finish", "expected"),
    [
        ("STOP", "stop"),
        ("MAX_TOKENS", "length"),
        ("SAFETY", "content_filter"),
        ("MALFORMED_FUNCTION_CALL", "error"),
    ],
)
async def test_finish_reason_mapping(
    client: httpx.AsyncClient,
    raw_finish: str,
    expected: str,
) -> None:
    with respx.mock() as router:
        router.post(GENERATE_URL).mock(
            return_value=httpx.Response(
                200, json=response_body("partial", finish_reason=raw_finish)
            )
        )
        result = await GeminiProvider(client).complete(request(), creds(), MODEL)

    assert result.finish_reason == expected


async def test_rate_limit_retry_after_is_honored(client: httpx.AsyncClient) -> None:
    with respx.mock() as router:
        router.post(GENERATE_URL).mock(
            return_value=httpx.Response(
                429,
                headers={"Retry-After": "2.5"},
                json={"error": {"message": "quota exceeded"}},
            )
        )
        with pytest.raises(RateLimitError) as excinfo:
            await GeminiProvider(client).complete(request(), creds(), MODEL)

    error = excinfo.value
    assert error.retry_after == 2.5
    assert error.retryable is True
    assert error.status_code == 429


async def test_auth_error(client: httpx.AsyncClient) -> None:
    with respx.mock() as router:
        router.post(GENERATE_URL).mock(
            return_value=httpx.Response(401, json={"error": {"message": "bad key"}})
        )
        with pytest.raises(AuthError) as excinfo:
            await GeminiProvider(client).complete(request(), creds(), MODEL)

    assert excinfo.value.status_code == 401
    assert excinfo.value.retryable is False


@pytest.mark.parametrize(
    ("status", "error_type"),
    [(400, BadRequestError), (500, ServerError)],
)
async def test_http_status_error_mapping(
    client: httpx.AsyncClient,
    status: int,
    error_type: type[ProviderError],
) -> None:
    with respx.mock() as router:
        router.post(GENERATE_URL).mock(
            return_value=httpx.Response(status, json={"error": {"message": "boom"}})
        )
        with pytest.raises(error_type):
            await GeminiProvider(client).complete(request(), creds(), MODEL)


async def test_timeout_maps_to_provider_timeout(client: httpx.AsyncClient) -> None:
    with respx.mock() as router:
        router.post(GENERATE_URL).mock(side_effect=httpx.ReadTimeout("timed out"))
        with pytest.raises(ProviderTimeoutError) as excinfo:
            await GeminiProvider(client).complete(request(), creds(), MODEL)

    assert excinfo.value.retryable is True


async def test_stream_emits_chunks_with_final_usage(client: httpx.AsyncClient) -> None:
    events = [
        {"candidates": [{"content": {"parts": [{"text": "Hel"}]}}]},
        {"candidates": [{"content": {"parts": [{"text": "lo"}]}}]},
        {"candidates": [{"content": {"parts": []}, "finishReason": "STOP"}]},
        {"usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 2}},
    ]
    sse = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    sse += "data: [DONE]\n\n"
    with respx.mock() as router:
        route = router.post(STREAM_URL).mock(
            return_value=httpx.Response(
                200,
                text=sse,
                headers={"content-type": "text/event-stream"},
            )
        )
        chunks = [chunk async for chunk in GeminiProvider(client).stream(request(), creds(), MODEL)]

    assert [chunk.delta[0].text for chunk in chunks if chunk.delta] == ["Hel", "lo"]
    assert chunks[-2].finish_reason == "stop"
    assert chunks[-1].usage == Usage(input_tokens=4, output_tokens=2)
    assert all(chunk.provider == "gemini" for chunk in chunks)
    assert all(chunk.model_used == MODEL for chunk in chunks)
    assert all(chunk.id for chunk in chunks)
    assert sent_body(route)["contents"][0]["parts"] == [{"text": "hello"}]


async def test_stream_safety_block_raises_content_filter(
    client: httpx.AsyncClient,
) -> None:
    sse = 'data: {"promptFeedback": {"blockReason": "SAFETY"}}\n\n'
    with respx.mock() as router:
        router.post(STREAM_URL).mock(
            return_value=httpx.Response(
                200,
                text=sse,
                headers={"content-type": "text/event-stream"},
            )
        )
        with pytest.raises(ContentFilterError, match="SAFETY"):
            async for _ in GeminiProvider(client).stream(request(), creds(), MODEL):
                pass


async def test_api_key_is_header_only_and_redacted(client: httpx.AsyncClient) -> None:
    echoed = {"error": {"message": f"invalid key {API_KEY}"}}
    with respx.mock() as router:
        route = router.post(GENERATE_URL).mock(return_value=httpx.Response(401, json=echoed))
        with pytest.raises(AuthError) as excinfo:
            await GeminiProvider(client).complete(request(), creds(), MODEL)

    sent_request = route.calls[0].request
    assert sent_request.headers["x-goog-api-key"] == API_KEY
    assert API_KEY not in str(sent_request.url)
    assert "key=" not in str(sent_request.url)
    assert API_KEY not in str(excinfo.value)
    assert API_KEY not in repr(excinfo.value)
    assert excinfo.value.detail is not None
    assert API_KEY not in excinfo.value.detail
    assert "***" in excinfo.value.detail


async def test_missing_api_key_raises_auth_error(client: httpx.AsyncClient) -> None:
    with respx.mock():
        with pytest.raises(AuthError, match="missing"):
            await GeminiProvider(client).complete(request(), Credentials(), MODEL)


async def test_validate_credentials_success(client: httpx.AsyncClient) -> None:
    with respx.mock() as router:
        route = router.get(MODELS_URL).mock(return_value=httpx.Response(200, json={"models": []}))
        assert await GeminiProvider(client).validate_credentials(creds()) is True

    assert route.calls[0].request.headers["x-goog-api-key"] == API_KEY


async def test_validate_credentials_rejects_bad_key(client: httpx.AsyncClient) -> None:
    with respx.mock() as router:
        router.get(MODELS_URL).mock(
            return_value=httpx.Response(401, json={"error": {"message": "bad key"}})
        )
        assert await GeminiProvider(client).validate_credentials(creds()) is False


async def test_validate_credentials_without_key_is_false(
    client: httpx.AsyncClient,
) -> None:
    with respx.mock():
        assert await GeminiProvider(client).validate_credentials(Credentials()) is False


async def test_custom_base_url_is_used(client: httpx.AsyncClient) -> None:
    custom = "https://gemini.internal/v1beta/"
    with respx.mock() as router:
        route = router.get("https://gemini.internal/v1beta/models").mock(
            return_value=httpx.Response(200, json={})
        )
        validated = await GeminiProvider(client).validate_credentials(
            Credentials(api_key=API_KEY, base_url=custom)
        )

    assert validated is True
    assert route.called


def test_registered_as_gemini() -> None:
    assert get_provider_class("gemini") is GeminiProvider
    assert GeminiProvider.name == "gemini"
