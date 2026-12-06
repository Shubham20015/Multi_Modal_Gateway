"""Table-driven contract tests for the router and its strategies."""

from __future__ import annotations

from decimal import Decimal

import pytest

from app.core.interfaces import ModelInfo, Price, Principal
from app.routing.router import NoEligibleModelError, Router
from app.schemas import (
    GenerationParams,
    ImageUrlPart,
    Message,
    RoutingOptions,
    RoutingStrategy,
    TextPart,
    UnifiedRequest,
)
from tests.fakes import (
    FakeCircuitBreaker,
    FakeLatencyStats,
    FakeModelRegistry,
    FakePricingTable,
    model_info,
)


def _price(input_per_1m: str, output_per_1m: str) -> Price:
    return Price(
        input_per_1m=Decimal(input_per_1m),
        output_per_1m=Decimal(output_per_1m),
    )


@pytest.fixture
def models() -> list[ModelInfo]:
    return [
        model_info(
            "text-cheap",
            provider="p1",
            capabilities=("text",),
            modalities=("text",),
            context_window=8_000,
            priority=1,
            weight=1.0,
        ),
        model_info(
            "vision-mid",
            provider="p2",
            capabilities=("text", "vision", "tools", "json_mode"),
            modalities=("text", "image"),
            context_window=128_000,
            priority=3,
            weight=2.0,
        ),
        model_info(
            "text-fast",
            provider="p3",
            capabilities=("text", "tools"),
            modalities=("text",),
            context_window=4_000,
            priority=2,
            weight=1.0,
        ),
    ]


@pytest.fixture
def registry(models: list[ModelInfo]) -> FakeModelRegistry:
    return FakeModelRegistry(models=models)


@pytest.fixture
def pricing() -> FakePricingTable:
    table = FakePricingTable()
    table.add("text-cheap", _price("1", "2"))
    table.add("vision-mid", _price("10", "20"))
    table.add("text-fast", _price("5", "10"))
    return table


@pytest.fixture
def latency() -> FakeLatencyStats:
    stats = FakeLatencyStats()
    stats.record("vision-mid", 10)
    stats.record("text-fast", 50)
    return stats


def request(
    model: str = "auto",
    *,
    strategy: RoutingStrategy = "explicit",
    fallbacks: list[str] | None = None,
    content: list[object] | None = None,
    messages: list[Message] | None = None,
    response_format: str = "text",
    max_cost: Decimal | None = None,
    allow: list[str] | None = None,
    deny: list[str] | None = None,
) -> UnifiedRequest:
    if messages is None:
        parts = content if content is not None else [TextPart(text="hello")]
        messages = [Message(role="user", content=parts)]  # type: ignore[arg-type]
    return UnifiedRequest(
        model=model,
        messages=messages,
        routing=RoutingOptions(
            strategy=strategy,
            fallbacks=fallbacks or [],
            max_cost_usd=max_cost,
            allow_providers=allow or [],
            deny_providers=deny or [],
        ),
        params=GenerationParams(response_format=response_format),  # type: ignore[arg-type]
    )


def ids(candidates: list[object]) -> list[str]:
    return [candidate.model_id for candidate in candidates]  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("strategy", "expected"),
    [
        ("cheapest", ["text-cheap", "text-fast", "vision-mid"]),
        ("lowest_latency", ["vision-mid", "text-fast", "text-cheap"]),
        ("priority", ["vision-mid", "text-fast", "text-cheap"]),
        ("explicit", ["text-cheap", "vision-mid", "text-fast"]),
    ],
)
def test_auto_strategies(
    registry: FakeModelRegistry,
    pricing: FakePricingTable,
    latency: FakeLatencyStats,
    strategy: RoutingStrategy,
    expected: list[str],
) -> None:
    router = Router(registry, pricing=pricing, latency=latency)

    plan = router.plan(request(strategy=strategy))

    assert ids(plan) == expected
    assert all(candidate.reason == strategy for candidate in plan)


def test_explicit_model_then_fallbacks_in_order(registry: FakeModelRegistry) -> None:
    router = Router(registry)

    plan = router.plan(
        request("text-cheap", fallbacks=["vision-mid", "text-fast"], strategy="cheapest")
    )

    assert ids(plan) == ["text-cheap", "vision-mid", "text-fast"]
    assert [candidate.reason for candidate in plan] == ["explicit", "fallback", "fallback"]


def test_explicit_alias_resolves_to_model(
    registry: FakeModelRegistry,
    models: list[ModelInfo],
) -> None:
    aliased = model_info("aliased-id", alias="friendly", provider="p9")
    registry.models = [*models, aliased]
    router = Router(registry)

    plan = router.plan(request("friendly"))

    assert ids(plan) == ["aliased-id"]


def test_cheapest_ties_break_by_model_id() -> None:
    registry = FakeModelRegistry(
        models=[
            model_info("b-model", provider="p"),
            model_info("a-model", provider="p"),
        ]
    )
    pricing = FakePricingTable()
    pricing.add("a-model", _price("1", "1"))
    pricing.add("b-model", _price("1", "1"))
    router = Router(registry, pricing=pricing)

    plan = router.plan(request(strategy="cheapest"))

    assert ids(plan) == ["a-model", "b-model"]


def test_lowest_latency_without_data_falls_back_to_cheapest(
    registry: FakeModelRegistry,
    pricing: FakePricingTable,
) -> None:
    no_data = Router(registry, pricing=pricing, latency=FakeLatencyStats())
    no_latency = Router(registry, pricing=pricing)

    assert ids(no_data.plan(request(strategy="lowest_latency"))) == [
        "text-cheap",
        "text-fast",
        "vision-mid",
    ]
    assert ids(no_latency.plan(request(strategy="lowest_latency"))) == [
        "text-cheap",
        "text-fast",
        "vision-mid",
    ]


def test_priority_uses_weight_then_model_id() -> None:
    registry = FakeModelRegistry(
        models=[
            model_info("low", provider="p", priority=1, weight=9.0),
            model_info("tie-b", provider="p", priority=2, weight=1.0),
            model_info("tie-a", provider="p", priority=2, weight=1.0),
            model_info("heavy", provider="p", priority=2, weight=5.0),
        ]
    )
    router = Router(registry)

    plan = router.plan(request(strategy="priority"))

    assert ids(plan) == ["heavy", "tie-a", "tie-b", "low"]


def test_explicit_auto_keeps_registry_order(registry: FakeModelRegistry) -> None:
    router = Router(registry)

    plan = router.plan(request(strategy="explicit"))

    assert ids(plan) == ["text-cheap", "vision-mid", "text-fast"]


def test_vision_request_never_returns_text_only_models(
    registry: FakeModelRegistry,
    pricing: FakePricingTable,
) -> None:
    router = Router(registry, pricing=pricing)
    content = [TextPart(text="describe"), ImageUrlPart(url="https://example.test/a.png")]

    plan = router.plan(request(content=content, strategy="cheapest"))

    assert ids(plan) == ["vision-mid"]


def test_fallback_never_violates_vision_capability(
    registry: FakeModelRegistry,
    pricing: FakePricingTable,
) -> None:
    router = Router(registry, pricing=pricing)
    content = [ImageUrlPart(url="https://example.test/a.png")]

    plan = router.plan(
        request("text-cheap", fallbacks=["text-fast", "vision-mid"], content=content)
    )

    assert ids(plan) == ["vision-mid"]
    assert plan[0].reason == "fallback"


def test_json_mode_requires_capability(registry: FakeModelRegistry) -> None:
    router = Router(registry)

    plan = router.plan(request(strategy="cheapest", response_format="json"))

    assert ids(plan) == ["vision-mid"]


def test_tool_role_requires_tools_capability(
    registry: FakeModelRegistry,
    pricing: FakePricingTable,
) -> None:
    router = Router(registry, pricing=pricing)
    messages = [Message(role="tool", content=[TextPart(text="result")])]

    plan = router.plan(request(strategy="cheapest", messages=messages))

    assert ids(plan) == ["text-fast", "vision-mid"]


def test_context_window_filter_uses_estimated_tokens(registry: FakeModelRegistry) -> None:
    router = Router(registry, estimate_tokens=lambda _request: 5_000)

    plan = router.plan(request(strategy="cheapest"))

    assert ids(plan) == ["text-cheap", "vision-mid"]

    larger = Router(registry, estimate_tokens=lambda _request: 10_000)
    assert ids(larger.plan(request(strategy="cheapest"))) == ["vision-mid"]


def test_max_cost_excludes_expensive_and_unpriced_models(
    registry: FakeModelRegistry,
    pricing: FakePricingTable,
) -> None:
    router = Router(registry, pricing=pricing)

    affordable = router.plan(request(strategy="cheapest", max_cost=Decimal("100")))
    assert ids(affordable) == ["text-cheap", "text-fast", "vision-mid"]

    with pytest.raises(NoEligibleModelError) as excinfo:
        router.plan(request(strategy="cheapest", max_cost=Decimal("0.00000001")))

    assert "max_cost_usd" in excinfo.value.exclusions["text-cheap"]

    unpriced = FakeModelRegistry(models=[model_info("free", provider="p")])
    with pytest.raises(NoEligibleModelError) as excinfo:
        Router(unpriced, pricing=pricing).plan(request(strategy="cheapest", max_cost=Decimal("1")))
    assert excinfo.value.exclusions["free"] == "price unavailable for max_cost_usd"


def test_missing_pricing_still_routes(registry: FakeModelRegistry) -> None:
    router = Router(registry)

    plan = router.plan(request(strategy="cheapest"))

    assert len(plan) == 3
    assert all(candidate.price is None for candidate in plan)
    assert all(candidate.estimated_cost_usd is None for candidate in plan)


def test_allow_and_deny_providers(registry: FakeModelRegistry, pricing: FakePricingTable) -> None:
    router = Router(registry, pricing=pricing)

    allowed = router.plan(request(strategy="cheapest", allow=["p3", "p2"]))
    assert ids(allowed) == ["text-fast", "vision-mid"]

    denied = router.plan(request(strategy="cheapest", deny=["p1", "p3"]))
    assert ids(denied) == ["vision-mid"]


def test_principal_allowed_models(registry: FakeModelRegistry, pricing: FakePricingTable) -> None:
    router = Router(registry, pricing=pricing)
    principal = Principal(key_id="key", allowed_models=frozenset({"text-fast"}))

    plan = router.plan(request(strategy="cheapest"), principal)

    assert ids(plan) == ["text-fast"]


def test_principal_allowed_models_matches_alias(registry: FakeModelRegistry) -> None:
    aliased = model_info("model-id", alias="cool-alias", provider="p")
    router = Router(FakeModelRegistry(models=[aliased]))
    principal = Principal(key_id="key", allowed_models=frozenset({"cool-alias"}))

    plan = router.plan(request("auto"), principal)

    assert ids(plan) == ["model-id"]


def test_disabled_models_are_excluded(registry: FakeModelRegistry) -> None:
    registry.models = [
        model_info("off", provider="p1", enabled=False),
        model_info("on", provider="p2"),
    ]
    router = Router(registry)

    with pytest.raises(NoEligibleModelError) as excinfo:
        router.plan(request("off"))
    assert excinfo.value.exclusions["off"] == "disabled"

    plan = router.plan(request("off", fallbacks=["on"]))
    assert ids(plan) == ["on"]


def test_unknown_model_records_reason_and_considers_fallbacks(
    registry: FakeModelRegistry,
) -> None:
    router = Router(registry)

    plan = router.plan(request("ghost", fallbacks=["text-cheap"]))
    assert ids(plan) == ["text-cheap"]

    with pytest.raises(NoEligibleModelError) as excinfo:
        router.plan(request("ghost", fallbacks=["other-ghost"]))

    assert excinfo.value.exclusions == {
        "ghost": "unknown model or alias",
        "other-ghost": "unknown model or alias",
    }
    assert excinfo.value.reasons == excinfo.value.exclusions
    assert "ghost" in str(excinfo.value)


def test_open_circuit_is_skipped(
    registry: FakeModelRegistry,
    pricing: FakePricingTable,
) -> None:
    breaker = FakeCircuitBreaker(open_providers={"p1"})
    router = Router(registry, pricing=pricing, breaker=breaker)

    plan = router.plan(request(strategy="cheapest"))

    assert ids(plan) == ["text-fast", "vision-mid"]


def test_open_circuit_everywhere_raises_with_reason(
    registry: FakeModelRegistry,
    pricing: FakePricingTable,
) -> None:
    breaker = FakeCircuitBreaker(open_providers={"p1", "p2", "p3"})
    router = Router(registry, pricing=pricing, breaker=breaker)

    with pytest.raises(NoEligibleModelError) as excinfo:
        router.plan(request(strategy="cheapest"))

    assert all("circuit open" in reason for reason in excinfo.value.exclusions.values())


def test_fallbacks_are_deduplicated(registry: FakeModelRegistry) -> None:
    router = Router(registry)

    plan = router.plan(request("text-cheap", fallbacks=["text-cheap", "vision-mid", "vision-mid"]))

    assert ids(plan) == ["text-cheap", "vision-mid"]


@pytest.mark.parametrize("strategy", ["explicit", "cheapest", "lowest_latency", "priority"])
def test_candidate_lists_have_no_duplicates(
    registry: FakeModelRegistry,
    pricing: FakePricingTable,
    latency: FakeLatencyStats,
    strategy: RoutingStrategy,
) -> None:
    router = Router(registry, pricing=pricing, latency=latency)
    plan = router.plan(request(strategy=strategy))

    model_ids = ids(plan)
    assert len(model_ids) == len(set(model_ids))


@pytest.mark.parametrize("strategy", ["explicit", "cheapest", "lowest_latency", "priority"])
def test_output_is_deterministic(
    registry: FakeModelRegistry,
    pricing: FakePricingTable,
    latency: FakeLatencyStats,
    strategy: RoutingStrategy,
) -> None:
    router = Router(registry, pricing=pricing, latency=latency)
    req = request(strategy=strategy)

    assert ids(router.plan(req)) == ids(router.plan(req))


def test_no_eligible_model_exposes_all_reasons(registry: FakeModelRegistry) -> None:
    router = Router(registry)
    content = [ImageUrlPart(url="https://example.test/a.png")]

    with pytest.raises(NoEligibleModelError) as excinfo:
        router.plan(request("text-cheap", content=content, response_format="json"))

    error = excinfo.value
    assert error.requested == "text-cheap"
    assert "missing modality: image" in error.exclusions["text-cheap"]
    assert "missing capability: json_mode" in error.exclusions["text-cheap"]
    assert error.reasons is not None
