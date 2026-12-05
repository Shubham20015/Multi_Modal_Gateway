"""Tests for the generic OpenAI-compatible adapter (GW-104)."""

from __future__ import annotations

import json

import httpx
import pytest
import respx

from app.providers.base import Credentials
from app.providers.errors import (
    AuthError,
    BadRequestError,
    ProviderTimeoutError,
    RateLimitError,
    ServerError,
)
from app.providers.openai_compatible import (
    OpenAICompatibleConfig,
    OpenAICompatibleProvider,
    normalize_usage,
    resolve_config,
)
from app.providers.registry import (
    available_providers,
    get_provider_class,
    load_builtin_providers,
)
from app.schemas import (
    GenerationParams,
    ImageBase64Part,
    ImageUrlPart,
    Message,
    TextPart,
    UnifiedRequest,
)

MISTRAL_BASE = "https://api.mistral.ai/v1"
LOCAL_BASE = "http://127.0.0.1:11434/v1"
API_KEY = "sk-test-secret-key-123"
MODEL = "mistral-small-latest"


def creds(
    base_url: str = MISTRAL_BASE,
    *,
    api_key: str | None = API_KEY,
    **extras: object,
) -> Credentials:
    return Credentials(api_key=api_key, base_url=base_url, extras=extras)


def local_creds(**extras: object) -> Credentials:
    return creds(LOCAL_BASE, api_key=None, require_auth=False, **extras)


def user_request(text: str = "hi", **params: object) -> UnifiedRequest:
    return UnifiedRequest(
        model=MODEL,
        messages=[Message(role="user", content=text)],
        params=GenerationParams(**params),
    )


def completion_payload(
    content: str = "Hello there!",
    *,
    finish_reason: str = "stop",
    response_id: str = "chatcmpl-1",
    usage: dict[str, object] | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "id": response_id,
        "object": "chat.completion",
        "model": MODEL,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
    }
    payload["usage"] = (
        usage
        if usage is not None
        else {
            "prompt_tokens": 10,
            "completion_tokens": 3,
            "total_tokens": 13,
            "prompt_tokens_details": {"cached_tokens": 4},
            "completion_tokens_details": {"reasoning_tokens": 1},
        }
    )
    return payload


def sse_body(events: list[dict[str, object]]) -> str:
    return "".join(f"data: {json.dumps(event)}\n\n" for event in events)


def test_provider_is_registered() -> None:
    assert get_provider_class("openai_compatible") is OpenAICompatibleProvider
    load_builtin_providers()
    assert "openai_compatible" in available_providers()


def test_resolve_config_reads_extras_and_defaults() -> None:
    config = resolve_config(
        creds(require_auth="false", usage_field="meta.usage", provider_name="mistral")
    )
    assert config.require_auth is False
    assert config.usage_field == "meta.usage"
    assert config.provider_name == "mistral"
    assert config.supports_seed is True
    assert config.supports_stream_options is True


def test_explicit_config_overrides_extras() -> None:
    config = resolve_config(
        creds(supports_seed=True, provider_name="mistral"),
        OpenAICompatibleConfig(supports_seed=False, provider_name="groq"),
    )
    assert config.supports_seed is False
    assert config.provider_name == "groq"
    assert config.require_auth is True


def test_invalid_extras_type_raises_bad_request() -> None:
    with pytest.raises(BadRequestError):
        resolve_config(creds(require_auth="sometimes"))


def test_normalize_usage_does_not_mutate_input() -> None:
    data: dict[str, object] = {"meta": {"usage": {"prompt_tokens": 2, "completion_tokens": 1}}}
    normalized = normalize_usage(data, "meta.usage")
    assert "usage" not in data
    assert normalized["usage"] == {"prompt_tokens": 2, "completion_tokens": 1}


async def test_complete_routes_two_base_urls_and_normalizes_results() -> None:
    with respx.mock() as router:
        mistral_route = router.post(f"{MISTRAL_BASE}/chat/completions").mock(
            return_value=httpx.Response(200, json=completion_payload("from mistral"))
        )
        local_route = router.post(f"{LOCAL_BASE}/chat/completions").mock(
            return_value=httpx.Response(
                200,
                json=completion_payload("from local", response_id="local-1"),
            )
        )
        async with httpx.AsyncClient() as client:
            provider = OpenAICompatibleProvider(client)
            mistral_result = await provider.complete(
                user_request(), creds(base_url=f"{MISTRAL_BASE}///"), MODEL
            )
            local_result = await provider.complete(user_request(), local_creds(), "llama3")

    assert mistral_route.called
    assert local_route.called
    assert mistral_result.output == [TextPart(text="from mistral")]
    assert mistral_result.usage.input_tokens == 10
    assert mistral_result.usage.output_tokens == 3
    assert mistral_result.usage.cached_input_tokens == 4
    assert mistral_result.usage.reasoning_tokens == 1
    assert mistral_result.provider_response_id == "chatcmpl-1"
    assert local_result.output == [TextPart(text="from local")]
    assert local_result.provider_response_id == "local-1"

    mistral_sent = json.loads(mistral_route.calls[0].request.content)
    local_sent = json.loads(local_route.calls[0].request.content)
    assert mistral_sent["model"] == MODEL
    assert mistral_sent["messages"] == [{"role": "user", "content": "hi"}]
    assert local_sent["model"] == "llama3"
    assert mistral_route.calls[0].request.headers["authorization"] == f"Bearer {API_KEY}"


async def test_local_no_auth_mode_sends_no_authorization_header() -> None:
    with respx.mock(assert_all_called=False) as router:
        route = router.post(f"{LOCAL_BASE}/chat/completions").mock(
            return_value=httpx.Response(
                200, json=completion_payload("local answer", response_id="local-1")
            )
        )
        models_route = router.get(f"{LOCAL_BASE}/models").mock(
            return_value=httpx.Response(200, json={"data": []})
        )
        async with httpx.AsyncClient() as client:
            provider = OpenAICompatibleProvider(client)
            result = await provider.complete(user_request(), local_creds(), "llama3")
            assert await provider.validate_credentials(local_creds()) is True

    assert result.output == [TextPart(text="local answer")]
    assert route.called
    assert "authorization" not in route.calls[0].request.headers
    assert not models_route.called


async def test_supports_seed_false_strips_seed() -> None:
    with respx.mock() as router:
        route = router.post(f"{MISTRAL_BASE}/chat/completions").mock(
            return_value=httpx.Response(200, json=completion_payload("ok"))
        )
        async with httpx.AsyncClient() as client:
            await OpenAICompatibleProvider(client).complete(
                user_request(seed=7),
                creds(supports_seed=False),
                MODEL,
            )

    sent = json.loads(route.calls[0].request.content)
    assert "seed" not in sent


async def test_supports_stream_options_false_omits_stream_options() -> None:
    body = "data: [DONE]\n\n"
    with respx.mock() as router:
        route = router.post(f"{MISTRAL_BASE}/chat/completions").mock(
            return_value=httpx.Response(
                200, text=body, headers={"content-type": "text/event-stream"}
            )
        )
        async with httpx.AsyncClient() as client:
            chunks = [
                chunk
                async for chunk in OpenAICompatibleProvider(client).stream(
                    user_request(),
                    creds(supports_stream_options=False),
                    MODEL,
                )
            ]

    assert chunks == []
    sent = json.loads(route.calls[0].request.content)
    assert sent["stream"] is True
    assert "stream_options" not in sent


async def test_usage_field_alias_is_parsed() -> None:
    payload = completion_payload("aliased")
    payload.pop("usage")
    payload["meta"] = {"usage": {"prompt_tokens": 21, "completion_tokens": 5, "total_tokens": 26}}

    with respx.mock() as router:
        route = router.post(f"{MISTRAL_BASE}/chat/completions").mock(
            return_value=httpx.Response(200, json=payload)
        )
        async with httpx.AsyncClient() as client:
            result = await OpenAICompatibleProvider(client).complete(
                user_request(),
                creds(usage_field="meta.usage", provider_name="custom"),
                MODEL,
            )

    assert route.called
    assert result.output == [TextPart(text="aliased")]
    assert result.usage.input_tokens == 21
    assert result.usage.output_tokens == 5


async def test_complete_translates_multimodal_messages_and_params() -> None:
    request = UnifiedRequest(
        model=MODEL,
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
        route = router.post(f"{MISTRAL_BASE}/chat/completions").mock(
            return_value=httpx.Response(200, json=completion_payload("ok"))
        )
        async with httpx.AsyncClient() as client:
            await OpenAICompatibleProvider(client).complete(request, creds(), MODEL)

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


async def test_complete_maps_401_to_auth_error_with_provider_name() -> None:
    with respx.mock() as router:
        router.post(f"{MISTRAL_BASE}/chat/completions").mock(
            return_value=httpx.Response(401, json={"error": {"message": "bad key"}})
        )
        async with httpx.AsyncClient() as client:
            with pytest.raises(AuthError) as exc_info:
                await OpenAICompatibleProvider(client).complete(
                    user_request(), creds(provider_name="mistral"), MODEL
                )

    assert exc_info.value.provider == "mistral"
    assert exc_info.value.retryable is False


async def test_complete_maps_429_with_retry_after() -> None:
    with respx.mock() as router:
        router.post(f"{MISTRAL_BASE}/chat/completions").mock(
            return_value=httpx.Response(
                429,
                headers={"Retry-After": "2.5"},
                json={"error": {"message": "rate limited"}},
            )
        )
        async with httpx.AsyncClient() as client:
            with pytest.raises(RateLimitError) as exc_info:
                await OpenAICompatibleProvider(client).complete(user_request(), creds(), MODEL)

    assert exc_info.value.retry_after == 2.5
    assert exc_info.value.retryable is True


async def test_complete_maps_500_to_server_error() -> None:
    with respx.mock() as router:
        router.post(f"{MISTRAL_BASE}/chat/completions").mock(
            return_value=httpx.Response(500, json={"error": {"message": "upstream exploded"}})
        )
        async with httpx.AsyncClient() as client:
            with pytest.raises(ServerError) as exc_info:
                await OpenAICompatibleProvider(client).complete(user_request(), creds(), MODEL)

    assert exc_info.value.retryable is True
    assert exc_info.value.status_code == 500


async def test_complete_maps_timeout() -> None:
    with respx.mock() as router:
        router.post(f"{MISTRAL_BASE}/chat/completions").mock(
            side_effect=httpx.ReadTimeout("timed out")
        )
        async with httpx.AsyncClient() as client:
            with pytest.raises(ProviderTimeoutError) as exc_info:
                await OpenAICompatibleProvider(client).complete(user_request(), creds(), MODEL)

    assert exc_info.value.retryable is True


async def test_missing_base_url_raises_bad_request() -> None:
    with respx.mock(assert_all_called=False):
        async with httpx.AsyncClient() as client:
            with pytest.raises(BadRequestError):
                await OpenAICompatibleProvider(client).complete(
                    user_request(),
                    Credentials(api_key=API_KEY),
                    MODEL,
                )


async def test_api_key_never_appears_in_exception_text() -> None:
    with respx.mock() as router:
        router.post(f"{MISTRAL_BASE}/chat/completions").mock(
            return_value=httpx.Response(401, json={"error": {"message": f"invalid key {API_KEY}"}})
        )
        async with httpx.AsyncClient() as client:
            with pytest.raises(AuthError) as exc_info:
                await OpenAICompatibleProvider(client).complete(user_request(), creds(), MODEL)

    error = exc_info.value
    assert API_KEY not in str(error)
    assert API_KEY not in repr(error)
    assert API_KEY not in (error.detail or "")


async def test_stream_yields_deltas_and_final_usage() -> None:
    events: list[dict[str, object]] = [
        {
            "id": "chatcmpl-stream",
            "model": MODEL,
            "choices": [{"index": 0, "delta": {"content": "Hel"}, "finish_reason": None}],
        },
        {
            "id": "chatcmpl-stream",
            "model": MODEL,
            "choices": [{"index": 0, "delta": {"content": "lo"}, "finish_reason": None}],
        },
        {
            "id": "chatcmpl-stream",
            "model": MODEL,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        },
        {
            "id": "chatcmpl-stream",
            "model": MODEL,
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
        route = router.post(f"{MISTRAL_BASE}/chat/completions").mock(
            return_value=httpx.Response(
                200, text=body, headers={"content-type": "text/event-stream"}
            )
        )
        async with httpx.AsyncClient() as client:
            chunks = [
                chunk
                async for chunk in OpenAICompatibleProvider(client).stream(
                    user_request(), creds(provider_name="groq"), MODEL
                )
            ]

    assert "".join(chunk.delta[0].text for chunk in chunks if chunk.delta) == "Hello"
    assert any(chunk.finish_reason == "stop" for chunk in chunks)
    assert all(chunk.provider == "groq" for chunk in chunks)
    final = chunks[-1]
    assert final.usage is not None
    assert final.usage.input_tokens == 5
    assert final.usage.output_tokens == 2
    assert final.id == "chatcmpl-stream"
    assert final.model_used == MODEL

    sent = json.loads(route.calls[0].request.content)
    assert sent["stream"] is True
    assert sent["stream_options"] == {"include_usage": True}


async def test_stream_http_error_is_read_before_mapping() -> None:
    with respx.mock() as router:
        router.post(f"{MISTRAL_BASE}/chat/completions").mock(
            return_value=httpx.Response(500, json={"error": {"message": "stream exploded"}})
        )
        async with httpx.AsyncClient() as client:
            with pytest.raises(ServerError) as exc_info:
                async for _ in OpenAICompatibleProvider(client).stream(
                    user_request(), creds(provider_name="vllm"), MODEL
                ):
                    pass

    assert exc_info.value.provider == "vllm"
    assert exc_info.value.status_code == 500


async def test_validate_credentials_uses_models_endpoint() -> None:
    with respx.mock() as router:
        route = router.get(f"{MISTRAL_BASE}/models").mock(
            return_value=httpx.Response(200, json={"data": []})
        )
        async with httpx.AsyncClient() as client:
            assert await OpenAICompatibleProvider(client).validate_credentials(creds()) is True

    assert route.calls[0].request.headers["authorization"] == f"Bearer {API_KEY}"


async def test_validate_credentials_returns_false_on_auth_error() -> None:
    with respx.mock() as router:
        router.get(f"{MISTRAL_BASE}/models").mock(return_value=httpx.Response(403))
        async with httpx.AsyncClient() as client:
            assert await OpenAICompatibleProvider(client).validate_credentials(creds()) is False
