"""Adapter contract harnesses (GW-110).

A harness hides everything provider-specific: the model name, credentials, the
wire URL, the recorded success payload, the SSE framing and the shape of the
translated request. The contract test module only uses this interface.

Adding an adapter means writing one :class:`AdapterHarness` subclass and
appending it to :data:`HARNESS_FACTORIES` - a single registration list. The
real harnesses speak each provider's wire format through ``respx`` so the
production adapter code is exercised end to end; :class:`FakeProviderHarness`
scripts the in-process fake and never touches HTTP.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar, Literal

import httpx
import respx

from app.providers.anthropic import AnthropicProvider
from app.providers.base import Credentials, LLMProvider
from app.providers.errors import (
    AuthError,
    ProviderError,
    ProviderTimeoutError,
    RateLimitError,
    ServerError,
)
from app.providers.gemini import DEFAULT_BASE_URL as GEMINI_BASE_URL
from app.providers.gemini import GeminiProvider
from app.providers.openai import OpenAIProvider
from app.schemas import (
    ImageBase64Part,
    StreamChunk,
    TextPart,
    UnifiedRequest,
)
from tests.fakes import FakeProvider, make_result

ErrorKind = Literal["auth", "rate_limit", "server", "timeout"]

FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures" / "providers"

RETRY_AFTER_S = 2.5
"""``Retry-After`` value every 429 fixture advertises."""

_STREAM_PIECES: tuple[str, ...] = ("Hel", "lo")


def load_fixture(slug: str) -> dict[str, Any]:
    """Load the sanitized recorded success payload for ``slug``."""
    path = FIXTURES_DIR / f"{slug}.json"
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def sse_data_body(events: Sequence[dict[str, Any]]) -> str:
    """Render JSON events as a data-only SSE body terminated with ``[DONE]``."""
    body = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
    return f"{body}data: [DONE]\n\n"


def openai_style_stream_sse(harness: AdapterHarness) -> str:
    """Build the chat-completions SSE body shared by OpenAI-shaped adapters."""
    stream_id = "chatcmpl-contract-stream"
    events: list[dict[str, Any]] = [
        {
            "id": stream_id,
            "model": harness.model,
            "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
        }
        for piece in harness.stream_pieces
    ]
    events.append(
        {
            "id": stream_id,
            "model": harness.model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
    )
    events.append(
        {
            "id": stream_id,
            "model": harness.model,
            "choices": [],
            "usage": {
                "prompt_tokens": harness.stream_input_tokens,
                "completion_tokens": harness.stream_output_tokens,
                "total_tokens": harness.stream_input_tokens + harness.stream_output_tokens,
            },
        }
    )
    return sse_data_body(events)


_OPENAI_PAYLOAD = load_fixture("openai")
_ANTHROPIC_PAYLOAD = load_fixture("anthropic")
_GEMINI_PAYLOAD = load_fixture("gemini")
_COMPATIBLE_PAYLOAD = load_fixture("openai_compatible")


class AdapterHarness(ABC):
    """One adapter under contract, plus the ability to arm each scenario."""

    slug: ClassVar[str]
    provider_name: ClassVar[str]
    model: ClassVar[str]
    supports_images: ClassVar[bool] = True

    secret: ClassVar[str] = "sk-contract-secret-never-log-me-0001"

    success_text: ClassVar[str]
    success_input_tokens: ClassVar[int]
    success_output_tokens: ClassVar[int]

    stream_pieces: ClassVar[tuple[str, ...]] = _STREAM_PIECES
    stream_input_tokens: ClassVar[int] = 1
    stream_output_tokens: ClassVar[int] = 1

    def __init__(self) -> None:
        self._route: respx.Route | None = None
        self._provider: LLMProvider | None = None

    @property
    def base_url(self) -> str | None:
        """Endpoint override; ``None`` means the adapter's production default."""
        return None

    @property
    def credentials(self) -> Credentials:
        """Credentials carrying the sentinel secret used by the leak tests."""
        return Credentials(api_key=self.secret, base_url=self.base_url)

    # -- provider construction --------------------------------------------

    @abstractmethod
    def build_provider(self, client: httpx.AsyncClient) -> LLMProvider:
        """Instantiate the adapter under test."""

    # -- arming scenarios --------------------------------------------------

    def arm_success(self, router: respx.Router, client: httpx.AsyncClient) -> LLMProvider:
        """Serve the recorded success payload and return the adapter."""
        self._route = router.post(self._route_url()).mock(
            return_value=httpx.Response(200, json=self.success_payload())
        )
        return self._track(client)

    def arm_error(
        self,
        router: respx.Router,
        client: httpx.AsyncClient,
        kind: ErrorKind,
    ) -> LLMProvider:
        """Arm an authentication, rate-limit, server or timeout failure."""
        url = self._route_url()
        if kind == "timeout":
            self._route = router.post(url).mock(side_effect=httpx.ReadTimeout("contract timeout"))
        else:
            self._route = router.post(url).mock(return_value=self._error_response(kind))
        return self._track(client)

    def arm_stream(self, router: respx.Router, client: httpx.AsyncClient) -> LLMProvider:
        """Serve a recorded-style SSE stream that ends with usage."""
        self._route = router.post(self._stream_route_url()).mock(
            return_value=httpx.Response(
                200,
                text=self.stream_sse(),
                headers={"content-type": "text/event-stream"},
            )
        )
        return self._track(client)

    # -- wire description --------------------------------------------------

    @abstractmethod
    def _route_url(self) -> str:
        """URL used by non-streaming completions."""

    def _stream_route_url(self) -> str:
        """URL used by streaming completions (usually the same)."""
        return self._route_url()

    @abstractmethod
    def success_payload(self) -> dict[str, Any]:
        """The recorded, sanitized success body for this adapter."""

    @abstractmethod
    def stream_sse(self) -> str:
        """A complete SSE body that yields :attr:`stream_pieces` and usage."""

    @abstractmethod
    def verify_request(self, request: UnifiedRequest) -> None:
        """Assert the adapter translated ``request`` into its wire format."""

    # -- shared helpers ----------------------------------------------------

    def _track(self, client: httpx.AsyncClient) -> LLMProvider:
        provider = self.build_provider(client)
        self._provider = provider
        return provider

    def _error_response(self, kind: ErrorKind) -> httpx.Response:
        status = {"auth": 401, "rate_limit": 429, "server": 500}[kind]
        headers = {"retry-after": str(RETRY_AFTER_S)} if kind == "rate_limit" else {}
        body = {"error": {"message": f"contract failure for key {self.secret}"}}
        return httpx.Response(status, json=body, headers=headers)

    def _sent_json(self) -> dict[str, Any]:
        assert self._route is not None, "harness did not arm an HTTP route"
        assert self._route.calls, "adapter made no HTTP request"
        content = self._route.calls[-1].request.content
        return json.loads(content)

    def _assert_roles(
        self,
        sent_messages: Sequence[dict[str, Any]],
        request: UnifiedRequest,
    ) -> None:
        expected = [message.role for message in request.messages]
        assert [message["role"] for message in sent_messages] == expected

    def _verify_openai_style(self, request: UnifiedRequest) -> None:
        sent = self._sent_json()["messages"]
        self._assert_roles(sent, request)
        if any(
            isinstance(part, ImageBase64Part)
            for message in request.messages
            for part in message.content
        ):
            assert "image_url" in json.dumps(sent)


class FakeProviderHarness(AdapterHarness):
    """The in-process fake, scripted directly without HTTP."""

    slug = "fake"
    provider_name = "fake"
    model = "fake-model"
    supports_images = True

    success_text = "Contract suite says hello from the fake provider."
    success_input_tokens = 7
    success_output_tokens = 3

    stream_input_tokens = 1
    stream_output_tokens = 1

    def build_provider(self, client: httpx.AsyncClient) -> LLMProvider:
        return FakeProvider()

    def arm_success(self, router: respx.Router, client: httpx.AsyncClient) -> LLMProvider:
        return self._script_success()

    def _script_success(self) -> LLMProvider:
        provider = FakeProvider(
            results=[
                make_result(
                    self.success_text,
                    input_tokens=self.success_input_tokens,
                    output_tokens=self.success_output_tokens,
                    finish_reason="stop",
                    provider_response_id="fake-contract-1",
                )
            ]
        )
        self._provider = provider
        return provider

    def arm_error(
        self,
        router: respx.Router,
        client: httpx.AsyncClient,
        kind: ErrorKind,
    ) -> LLMProvider:
        errors: dict[ErrorKind, ProviderError] = {
            "auth": AuthError("contract auth failure", provider=self.provider_name),
            "rate_limit": RateLimitError(
                "contract rate limit",
                provider=self.provider_name,
                retry_after=RETRY_AFTER_S,
            ),
            "server": ServerError(
                "contract server failure",
                provider=self.provider_name,
                status_code=500,
            ),
            "timeout": ProviderTimeoutError(provider=self.provider_name),
        }
        provider = FakeProvider(results=[errors[kind]])
        self._provider = provider
        return provider

    def arm_stream(self, router: respx.Router, client: httpx.AsyncClient) -> LLMProvider:
        script = [
            StreamChunk(
                id="fake-contract-stream",
                model_used=self.model,
                provider=self.provider_name,
                delta=[TextPart(text=piece)],
            )
            for piece in self.stream_pieces
        ]
        provider = FakeProvider(stream_scripts=[script])
        self._provider = provider
        return provider

    def _route_url(self) -> str:
        return "fake://contract"

    def success_payload(self) -> dict[str, Any]:
        return {}

    def stream_sse(self) -> str:
        return ""

    def verify_request(self, request: UnifiedRequest) -> None:
        assert isinstance(self._provider, FakeProvider)
        assert self._provider.calls, "fake provider was never called"
        recorded_request, recorded_model, _ = self._provider.calls[-1]
        assert recorded_request == request
        assert recorded_model == self.model


class OpenAIHarness(AdapterHarness):
    """OpenAI chat completions over the standard endpoint."""

    slug = "openai"
    provider_name = "openai"
    model = "gpt-4o-mini"
    supports_images = True

    success_text = _OPENAI_PAYLOAD["choices"][0]["message"]["content"]
    success_input_tokens = _OPENAI_PAYLOAD["usage"]["prompt_tokens"]
    success_output_tokens = _OPENAI_PAYLOAD["usage"]["completion_tokens"]

    stream_input_tokens = 4
    stream_output_tokens = 2

    def build_provider(self, client: httpx.AsyncClient) -> LLMProvider:
        return OpenAIProvider(client)

    def _route_url(self) -> str:
        return "https://api.openai.com/v1/chat/completions"

    def success_payload(self) -> dict[str, Any]:
        return _OPENAI_PAYLOAD

    def stream_sse(self) -> str:
        return openai_style_stream_sse(self)

    def verify_request(self, request: UnifiedRequest) -> None:
        self._verify_openai_style(request)


class AnthropicHarness(AdapterHarness):
    """Anthropic Messages API."""

    slug = "anthropic"
    provider_name = "anthropic"
    model = "claude-3-5-sonnet-20241022"
    supports_images = True

    success_text = _ANTHROPIC_PAYLOAD["content"][0]["text"]
    success_input_tokens = _ANTHROPIC_PAYLOAD["usage"]["input_tokens"]
    success_output_tokens = _ANTHROPIC_PAYLOAD["usage"]["output_tokens"]

    stream_input_tokens = 4
    stream_output_tokens = 2

    def build_provider(self, client: httpx.AsyncClient) -> LLMProvider:
        return AnthropicProvider(client)

    def _route_url(self) -> str:
        return "https://api.anthropic.com/v1/messages"

    def success_payload(self) -> dict[str, Any]:
        return _ANTHROPIC_PAYLOAD

    def stream_sse(self) -> str:
        message_id = "msg_contract_stream"
        events: list[dict[str, Any]] = [
            {
                "type": "message_start",
                "message": {
                    "id": message_id,
                    "type": "message",
                    "role": "assistant",
                    "model": self.model,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {
                        "input_tokens": self.stream_input_tokens,
                        "output_tokens": 0,
                    },
                },
            },
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
        ]
        events.extend(
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": piece},
            }
            for piece in self.stream_pieces
        )
        events.extend(
            [
                {"type": "content_block_stop", "index": 0},
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                    "usage": {"output_tokens": self.stream_output_tokens},
                },
                {"type": "message_stop"},
            ]
        )
        return "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)

    def verify_request(self, request: UnifiedRequest) -> None:
        body = self._sent_json()
        non_system = [message for message in request.messages if message.role != "system"]
        assert [message["role"] for message in body["messages"]] == [
            message.role for message in non_system
        ]

        system_messages = [message for message in request.messages if message.role == "system"]
        if system_messages:
            expected = "\n\n".join(
                part.text
                for message in system_messages
                for part in message.content
                if isinstance(part, TextPart)
            )
            assert body["system"] == expected

        if any(
            isinstance(part, ImageBase64Part)
            for message in request.messages
            for part in message.content
        ):
            assert any(
                block.get("type") == "image"
                for message in body["messages"]
                for block in message["content"]
            )


class GeminiHarness(AdapterHarness):
    """Google Gemini ``generateContent``/``streamGenerateContent``."""

    slug = "gemini"
    provider_name = "gemini"
    model = "gemini-1.5-flash"
    supports_images = True

    success_text = _GEMINI_PAYLOAD["candidates"][0]["content"]["parts"][0]["text"]
    success_input_tokens = _GEMINI_PAYLOAD["usageMetadata"]["promptTokenCount"]
    success_output_tokens = _GEMINI_PAYLOAD["usageMetadata"]["candidatesTokenCount"]

    stream_input_tokens = 4
    stream_output_tokens = 2

    def build_provider(self, client: httpx.AsyncClient) -> LLMProvider:
        return GeminiProvider(client)

    def _generate_url(self, method: str) -> str:
        return f"{GEMINI_BASE_URL}/models/{self.model}:{method}"

    def _route_url(self) -> str:
        return self._generate_url("generateContent")

    def _stream_route_url(self) -> str:
        return f"{self._generate_url('streamGenerateContent')}?alt=sse"

    def success_payload(self) -> dict[str, Any]:
        return _GEMINI_PAYLOAD

    def stream_sse(self) -> str:
        events: list[dict[str, Any]] = [
            {"candidates": [{"content": {"parts": [{"text": piece}]}}]}
            for piece in self.stream_pieces
        ]
        events.append({"candidates": [{"content": {"parts": []}, "finishReason": "STOP"}]})
        events.append(
            {
                "usageMetadata": {
                    "promptTokenCount": self.stream_input_tokens,
                    "candidatesTokenCount": self.stream_output_tokens,
                }
            }
        )
        return sse_data_body(events)

    def verify_request(self, request: UnifiedRequest) -> None:
        body = self._sent_json()
        non_system = [message for message in request.messages if message.role != "system"]
        expected_roles = [
            "model" if message.role == "assistant" else message.role for message in non_system
        ]
        assert [content["role"] for content in body["contents"]] == expected_roles

        system_messages = [message for message in request.messages if message.role == "system"]
        if system_messages:
            expected = "\n\n".join(
                part.text
                for message in system_messages
                for part in message.content
                if isinstance(part, TextPart)
            )
            assert body["systemInstruction"]["parts"][0]["text"] == expected

        if any(
            isinstance(part, ImageBase64Part)
            for message in request.messages
            for part in message.content
        ):
            parts = [part for content in body["contents"] for part in content["parts"]]
            assert any("inlineData" in part for part in parts)


class OpenAICompatibleHarness(AdapterHarness):
    """The generic OpenAI-shaped adapter pointing at a custom base URL."""

    slug = "openai_compatible"
    provider_name = "openai_compatible"
    model = "llama-3.1-70b-versatile"
    supports_images = True

    base_url_value = "https://openai-compatible.contract.test/v1"

    success_text = _COMPATIBLE_PAYLOAD["choices"][0]["message"]["content"]
    success_input_tokens = _COMPATIBLE_PAYLOAD["usage"]["prompt_tokens"]
    success_output_tokens = _COMPATIBLE_PAYLOAD["usage"]["completion_tokens"]

    stream_input_tokens = 4
    stream_output_tokens = 2

    @property
    def base_url(self) -> str | None:
        return self.base_url_value

    def build_provider(self, client: httpx.AsyncClient) -> LLMProvider:
        # Imported lazily: GW-104 lands independently, and collection must
        # keep working while its module is still in flight.
        from app.providers.openai_compatible import OpenAICompatibleProvider

        return OpenAICompatibleProvider(client)

    def _route_url(self) -> str:
        return f"{self.base_url_value}/chat/completions"

    def success_payload(self) -> dict[str, Any]:
        return _COMPATIBLE_PAYLOAD

    def stream_sse(self) -> str:
        return openai_style_stream_sse(self)

    def verify_request(self, request: UnifiedRequest) -> None:
        self._verify_openai_style(request)


HARNESS_FACTORIES: list[type[AdapterHarness]] = [
    FakeProviderHarness,
    OpenAIHarness,
    AnthropicHarness,
    GeminiHarness,
    OpenAICompatibleHarness,
]
"""Single registration list. Add one harness class per adapter."""


__all__ = [
    "HARNESS_FACTORIES",
    "AdapterHarness",
    "AnthropicHarness",
    "ErrorKind",
    "FakeProviderHarness",
    "GeminiHarness",
    "OpenAICompatibleHarness",
    "OpenAIHarness",
    "RETRY_AFTER_S",
    "load_fixture",
]
