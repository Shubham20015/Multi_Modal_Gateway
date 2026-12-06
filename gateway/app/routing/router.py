"""Model routing: capability filtering, constraint filtering and strategies.

The router turns a :class:`~app.schemas.UnifiedRequest` into an ordered list of
:class:`~app.routing.strategies.Candidate` objects. Every candidate has already
passed the capability, modality, context-window, cost, provider, principal and
circuit-breaker constraints, so the executor can simply try them in order.

All ordering rules are deterministic: ties are broken by model id (or by the
strategy-specific rule described below), so the same inputs always produce the
same plan.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from decimal import Decimal

from app.core.interfaces import (
    CircuitBreaker,
    LatencyStats,
    ModelInfo,
    ModelRegistry,
    Price,
    PricingTable,
    Principal,
)
from app.routing.strategies import Candidate
from app.schemas import (
    AudioPart,
    ImageBase64Part,
    ImageUrlPart,
    RoutingStrategy,
    TextPart,
    UnifiedRequest,
)
from app.services.cost import estimate_cost
from app.services.tokens import estimate_prompt_tokens

__all__ = ["NoEligibleModelError", "Router"]

_ZERO = Decimal("0")


class NoEligibleModelError(Exception):
    """No model satisfied the request's capability and constraint filters.

    ``exclusions`` maps each considered model (id, alias or requested name) to
    a human-readable reason. ``reasons`` exposes the same mapping for callers
    that prefer that name.
    """

    def __init__(
        self,
        requested: str,
        reasons: Mapping[str, str] | Sequence[tuple[str, str]],
    ) -> None:
        if isinstance(reasons, Mapping):
            mapping = {str(model): str(reason) for model, reason in reasons.items()}
        else:
            mapping = {str(model): str(reason) for model, reason in reasons}

        self.requested = requested
        self.exclusions: dict[str, str] = mapping
        self.reasons: dict[str, str] = dict(mapping)

        detail = "; ".join(f"{model}: {reason}" for model, reason in sorted(mapping.items()))
        if not detail:
            detail = "no candidates were considered"
        super().__init__(f"no eligible model for {requested!r}: {detail}")


@dataclass(frozen=True, slots=True)
class _RequestProfile:
    """Request facts derived once per ``plan`` call."""

    modalities: frozenset[str]
    capabilities: frozenset[str]
    estimated_tokens: int


class Router:
    """Resolve a request into an ordered list of eligible candidates.

    Args:
        registry: source of model metadata and alias resolution.
        pricing: optional pricing table used to estimate cost per candidate.
        breaker: optional circuit breaker; open circuits are skipped.
        latency: optional rolling latency data for ``lowest_latency``.
        estimate_tokens: override for prompt-token estimation; defaults to
            :func:`app.services.tokens.estimate_prompt_tokens`.
        now: clock used for pricing lookup; defaults to ``datetime.now(UTC)``.
    """

    def __init__(
        self,
        registry: ModelRegistry,
        pricing: PricingTable | None = None,
        breaker: CircuitBreaker | None = None,
        latency: LatencyStats | None = None,
        *,
        estimate_tokens: Callable[[UnifiedRequest], int] | None = None,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self._registry = registry
        self._pricing = pricing
        self._breaker = breaker
        self._latency = latency
        self._estimate_tokens = estimate_tokens or estimate_prompt_tokens
        self._now = now or (lambda: datetime.now(UTC))

    def plan(
        self,
        request: UnifiedRequest,
        principal: Principal | None = None,
    ) -> list[Candidate]:
        """Return the ordered candidates for ``request``.

        Raises:
            NoEligibleModelError: when no model passes every filter.
        """
        profile = self._profile(request)
        at = self._now()
        exclusions: dict[str, str] = {}
        candidates: list[Candidate] = []
        seen: set[str] = set()

        if request.model == "auto":
            for model in self._registry.list():
                if model.id in seen:
                    continue
                seen.add(model.id)
                candidate, reasons = self._evaluate(
                    model, request, principal, profile, at, request.routing.strategy
                )
                if candidate is None:
                    exclusions[model.id] = _join(reasons)
                else:
                    candidates.append(candidate)
            candidates = self._rank(candidates, request.routing.strategy)
        else:
            targets: list[tuple[str, str]] = [(request.model, "explicit")]
            targets.extend((fallback, "fallback") for fallback in request.routing.fallbacks)

            for name, reason in targets:
                resolved = self._resolve(name, exclusions)
                if resolved is None or resolved.id in seen:
                    continue
                seen.add(resolved.id)
                candidate, reasons = self._evaluate(
                    resolved, request, principal, profile, at, reason
                )
                if candidate is None:
                    exclusions[resolved.id] = _join(reasons)
                else:
                    candidates.append(candidate)

        if not candidates:
            raise NoEligibleModelError(request.model, exclusions)
        return candidates

    def _profile(self, request: UnifiedRequest) -> _RequestProfile:
        modalities: set[str] = set()
        capabilities: set[str] = set()
        for message in request.messages:
            if message.role == "tool":
                capabilities.add("tools")
            for part in message.content:
                if isinstance(part, TextPart):
                    modalities.add("text")
                elif isinstance(part, (ImageUrlPart, ImageBase64Part)):
                    modalities.add("image")
                elif isinstance(part, AudioPart):
                    modalities.add("audio")

        if request.params.response_format == "json":
            capabilities.add("json_mode")

        return _RequestProfile(
            modalities=frozenset(modalities),
            capabilities=frozenset(capabilities),
            estimated_tokens=self._estimate_tokens(request),
        )

    def _resolve(self, name: str, exclusions: dict[str, str]) -> ModelInfo | None:
        try:
            return self._registry.get(name)
        except KeyError:
            exclusions[name] = "unknown model or alias"
            return None

    def _evaluate(
        self,
        model: ModelInfo,
        request: UnifiedRequest,
        principal: Principal | None,
        profile: _RequestProfile,
        at: datetime,
        reason: str,
    ) -> tuple[Candidate | None, list[str]]:
        reasons: list[str] = []

        if not model.enabled:
            reasons.append("disabled")

        missing_modalities = sorted(profile.modalities - model.input_modalities)
        if missing_modalities:
            reasons.append(f"missing modality: {', '.join(missing_modalities)}")

        missing_capabilities = sorted(
            capability for capability in profile.capabilities if not model.supports(capability)
        )
        if missing_capabilities:
            reasons.append(f"missing capability: {', '.join(missing_capabilities)}")

        if model.context_window > 0 and profile.estimated_tokens > model.context_window:
            reasons.append(
                f"context window {model.context_window} < "
                f"{profile.estimated_tokens} estimated tokens"
            )

        routing = request.routing
        if routing.allow_providers and model.provider not in routing.allow_providers:
            reasons.append(f"provider {model.provider!r} not in allow_providers")
        if model.provider in routing.deny_providers:
            reasons.append(f"provider {model.provider!r} is denied")

        allowed_models = principal.allowed_models if principal is not None else None
        if (
            allowed_models is not None
            and model.id not in allowed_models
            and model.alias not in allowed_models
        ):
            reasons.append("model not allowed for principal")

        price = self._price(model, at)
        cost = estimate_cost(request, model, price) if price is not None else None

        max_cost = routing.max_cost_usd
        if max_cost is not None:
            if cost is None:
                reasons.append("price unavailable for max_cost_usd")
            elif cost > max_cost:
                reasons.append(f"estimated cost {cost} exceeds max_cost_usd {max_cost}")

        if self._breaker is not None and self._breaker.state(model.provider, model.id) == "open":
            reasons.append(f"circuit open for provider {model.provider!r}")

        if reasons:
            return None, reasons
        return (
            Candidate(
                model=model,
                provider=model.provider,
                estimated_cost_usd=cost,
                reason=reason,
                price=price,
            ),
            [],
        )

    def _price(self, model: ModelInfo, at: datetime) -> Price | None:
        if self._pricing is None:
            return None
        return self._pricing.price_for(model.id, at)

    def _rank(
        self,
        candidates: list[Candidate],
        strategy: RoutingStrategy,
    ) -> list[Candidate]:
        if strategy == "cheapest":
            ordered = sorted(candidates, key=_cheapest_key)
        elif strategy == "lowest_latency":
            ordered = sorted(candidates, key=self._latency_key)
        elif strategy == "priority":
            ordered = sorted(candidates, key=_priority_key)
        else:
            # ``explicit`` over all eligible models keeps registry order.
            ordered = list(candidates)
        return [replace(candidate, reason=strategy) for candidate in ordered]

    def _latency_key(self, candidate: Candidate) -> tuple[bool, float, bool, Decimal, str]:
        p50 = self._latency.p50(candidate.model_id) if self._latency is not None else None
        return (
            p50 is None,
            p50 if p50 is not None else 0.0,
            candidate.estimated_cost_usd is None,
            candidate.estimated_cost_usd if candidate.estimated_cost_usd is not None else _ZERO,
            candidate.model_id,
        )


def _cheapest_key(candidate: Candidate) -> tuple[bool, Decimal, str]:
    cost = candidate.estimated_cost_usd
    return (cost is None, cost if cost is not None else _ZERO, candidate.model_id)


def _priority_key(candidate: Candidate) -> tuple[int, float, str]:
    return (-candidate.model.priority, -candidate.model.weight, candidate.model_id)


def _join(reasons: Sequence[str]) -> str:
    return "; ".join(reasons)
