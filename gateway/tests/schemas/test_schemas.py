"""Tests for the unified request/response schemas (GW-002)."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from app.schemas import (
    AudioPart,
    Cost,
    ErrorResponse,
    FallbackAttempt,
    GenerationParams,
    ImageBase64Part,
    ImageUrlPart,
    Message,
    RoutingOptions,
    StreamChunk,
    TextPart,
    UnifiedRequest,
    UnifiedResponse,
    Usage,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "schemas"


def _load_fixture(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((FIXTURES / name).read_text())
    return data


ALL_MODELS: list[BaseModel] = [
    TextPart(text="hello"),
    ImageUrlPart(url="https://example.com/a.png", detail="low"),
    ImageBase64Part(media_type="image/png", data="iVBORw0KGgo="),
    AudioPart(media_type="audio/wav", data="UklGRg=="),
    AudioPart(media_type="audio/mp3", url="https://example.com/a.mp3"),
    Message(role="user", content="hello"),
    Message(role="user", content=[TextPart(text="hello")]),
    RoutingOptions(
        strategy="priority",
        fallbacks=["a", "b"],
        max_cost_usd=Decimal("1.5"),
        timeout_s=12.5,
        allow_providers=["openai"],
        deny_providers=["legacy"],
    ),
    GenerationParams(
        temperature=1.2,
        top_p=0.8,
        max_tokens=256,
        stop=["\n"],
        seed=7,
        response_format="json",
    ),
    UnifiedRequest(
        model="auto",
        messages=[Message(role="user", content="hi")],
        stream=True,
        request_id="req_1",
    ),
    Usage(input_tokens=10, output_tokens=5, cached_input_tokens=2, reasoning_tokens=1),
    Cost(
        input_usd=Decimal("0.01"),
        output_usd=Decimal("0.02"),
        total_usd=Decimal("0.03"),
    ),
    FallbackAttempt(
        model="gpt-4o",
        provider="openai",
        status="failed",
        error_code="rate_limited",
        latency_ms=100,
    ),
    UnifiedResponse(
        id="resp_1",
        model_used="gpt-4o-mini",
        provider="openai",
        output=[TextPart(text="ok")],
        usage=Usage(input_tokens=1, output_tokens=1),
        cost=Cost(),
        latency_ms=50,
        fallback_trace=[],
        finish_reason="stop",
    ),
    StreamChunk(
        id="resp_1",
        model_used="gpt-4o-mini",
        provider="openai",
        delta=[TextPart(text="ok")],
    ),
    ErrorResponse(code="bad_request", message="nope", request_id="req_1"),
]


@pytest.mark.parametrize("instance", ALL_MODELS, ids=lambda item: type(item).__name__)
def test_round_trip(instance: BaseModel) -> None:
    dumped = instance.model_dump(mode="json")
    restored = type(instance).model_validate(dumped)
    assert restored == instance
    assert restored.model_dump(mode="json") == dumped


def test_plain_string_and_text_part_messages_are_identical() -> None:
    from_string = Message(role="user", content="hello")
    from_part = Message(role="user", content=[TextPart(text="hello")])
    assert from_string == from_part
    assert from_string.model_dump() == from_part.model_dump()
    assert isinstance(from_string.content, list)


def test_request_fixtures_validate() -> None:
    text_request = UnifiedRequest.model_validate(_load_fixture("request_text.json"))
    assert isinstance(text_request.messages[0].content, list)
    assert text_request.messages[0].content == [TextPart(text="You are a helpful assistant.")]
    assert text_request.routing.strategy == "explicit"

    multi_request = UnifiedRequest.model_validate(_load_fixture("request_multimodal.json"))
    assert multi_request.stream is True
    assert multi_request.routing.max_cost_usd == Decimal("0.05")
    assert len(multi_request.messages[0].content) == 4


def test_response_fixtures_validate() -> None:
    response = UnifiedResponse.model_validate(_load_fixture("response.json"))
    assert response.finish_reason == "stop"
    assert response.cost.total_usd == Decimal("0.0045")
    assert len(response.fallback_trace) == 2

    error = ErrorResponse.model_validate(_load_fixture("error.json"))
    assert error.code == "upstream_timeout"

    chunk = StreamChunk.model_validate(_load_fixture("stream_chunk.json"))
    assert chunk.delta == [TextPart(text="Hel")]


def test_request_requires_at_least_one_message() -> None:
    with pytest.raises(ValidationError):
        UnifiedRequest(model="auto", messages=[])


@pytest.mark.parametrize("content", ["", "   ", []])
def test_empty_content_is_rejected(content: str | list[Any]) -> None:
    with pytest.raises(ValidationError):
        Message(role="user", content=content)


@pytest.mark.parametrize("max_cost", [Decimal("0"), Decimal("-1.5")])
def test_max_cost_must_be_positive(max_cost: Decimal) -> None:
    with pytest.raises(ValidationError):
        RoutingOptions(max_cost_usd=max_cost)


def test_positive_max_cost_is_accepted() -> None:
    options = RoutingOptions(max_cost_usd=Decimal("0.01"))
    assert options.max_cost_usd == Decimal("0.01")


@pytest.mark.parametrize("model", [UnifiedRequest, UnifiedResponse])
def test_json_schema_is_serializable(model: type[BaseModel]) -> None:
    schema = model.model_json_schema()
    encoded = json.dumps(schema)
    assert json.loads(encoded) == schema


FIXTURE_MODELS: dict[str, type[BaseModel]] = {
    "request_text.json": UnifiedRequest,
    "request_multimodal.json": UnifiedRequest,
    "response.json": UnifiedResponse,
    "error.json": ErrorResponse,
    "stream_chunk.json": StreamChunk,
}


@pytest.mark.parametrize(("name", "model"), FIXTURE_MODELS.items(), ids=list(FIXTURE_MODELS))
def test_fixtures_round_trip(name: str, model: type[BaseModel]) -> None:
    payload = _load_fixture(name)
    instance = model.model_validate(payload)
    dumped = instance.model_dump(mode="json")
    assert model.model_validate(dumped) == instance


def test_cost_serializes_as_json_number() -> None:
    cost = Cost(input_usd=Decimal("0.01"), output_usd=Decimal("0.02"), total_usd=Decimal("0.03"))
    dumped = cost.model_dump(mode="json")
    assert dumped["input_usd"] == 0.01
    assert isinstance(dumped["total_usd"], float)


def test_cost_rounds_float_noise() -> None:
    cost = Cost(total_usd=0.1 + 0.2)  # type: ignore[arg-type]
    assert cost.total_usd == Decimal("0.3")


def test_message_content_is_always_a_list() -> None:
    message = Message(role="user", content="hello")
    assert isinstance(message.content, list)
    assert message.model_dump(mode="json")["content"] == [{"type": "text", "text": "hello"}]


def test_stop_string_is_normalized_to_list() -> None:
    assert GenerationParams(stop="\n").stop == ["\n"]


@pytest.mark.parametrize("stop", ["", [""]])
def test_empty_stop_sequence_is_rejected(stop: str | list[str]) -> None:
    with pytest.raises(ValidationError):
        GenerationParams(stop=stop)


@pytest.mark.parametrize("timeout", [0, -1.0])
def test_timeout_must_be_positive(timeout: float) -> None:
    with pytest.raises(ValidationError):
        RoutingOptions(timeout_s=timeout)


@pytest.mark.parametrize(
    "params",
    [
        {"max_tokens": 0},
        {"temperature": -0.1},
        {"temperature": 2.1},
        {"top_p": -0.1},
        {"top_p": 1.1},
    ],
)
def test_generation_param_bounds(params: dict[str, float]) -> None:
    with pytest.raises(ValidationError):
        GenerationParams(**params)


@pytest.mark.parametrize(
    "audio",
    [
        {"media_type": "audio/wav"},
        {"media_type": "audio/wav", "data": "AAA", "url": "https://example.com/a.mp3"},
        {"media_type": "text/plain", "data": "AAA"},
    ],
)
def test_invalid_audio_parts_are_rejected(audio: dict[str, str]) -> None:
    with pytest.raises(ValidationError):
        AudioPart(**audio)


def test_image_media_type_must_be_an_image() -> None:
    with pytest.raises(ValidationError):
        ImageBase64Part(media_type="text/plain", data="AAA")


def test_unknown_content_part_type_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Message(role="user", content=[{"type": "video", "url": "https://example.com/v.mp4"}])


def test_extra_fields_are_rejected_on_requests() -> None:
    with pytest.raises(ValidationError):
        UnifiedRequest(model="auto", messages=[{"role": "user", "content": "hi"}], extra="nope")


@pytest.mark.parametrize("field", ["input_usd", "output_usd", "total_usd"])
def test_cost_cannot_be_negative(field: str) -> None:
    with pytest.raises(ValidationError):
        Cost(**{field: Decimal("-0.01")})


def test_usage_cannot_be_negative() -> None:
    with pytest.raises(ValidationError):
        Usage(input_tokens=-1, output_tokens=0)


def test_openapi_schema_renders_without_dangling_refs() -> None:
    from fastapi import FastAPI

    from app.main import create_app

    # The real app has no schema-bearing routes yet (GW-301 adds them), so
    # render a probe app that exposes the contract models.
    probe = FastAPI()

    @probe.post("/echo")
    async def echo(request: UnifiedRequest) -> UnifiedResponse:  # pragma: no cover
        raise NotImplementedError

    spec = probe.openapi()
    json.dumps(spec)

    refs: list[str] = []

    def collect(node: Any) -> None:
        if isinstance(node, dict):
            if "$ref" in node:
                refs.append(node["$ref"])
            for value in node.values():
                collect(value)
        elif isinstance(node, list):
            for value in node:
                collect(value)

    collect(spec)
    assert refs
    for ref in refs:
        assert ref.startswith("#/components/schemas/")
        assert ref.removeprefix("#/components/schemas/") in spec["components"]["schemas"]
    assert "Message" in spec["components"]["schemas"]

    # The application's own OpenAPI document still renders.
    json.dumps(create_app().openapi())
