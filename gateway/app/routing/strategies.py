"""Routing candidates shared by the router and the executor.

A :class:`Candidate` is one concrete model/provider pair the router is willing
to try, in the order the executor should attempt it.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from app.core.interfaces import ModelInfo, Price

__all__ = ["Candidate"]


@dataclass(frozen=True, slots=True)
class Candidate:
    """A routable model, optionally with its price and estimated cost.

    ``reason`` records why the router selected the candidate (for example
    ``explicit``, ``fallback`` or ``cheapest``) so API responses and tests can
    explain a routing decision.
    """

    model: ModelInfo
    provider: str
    estimated_cost_usd: Decimal | None = None
    reason: str = ""
    price: Price | None = None

    @property
    def model_id(self) -> str:
        """The gateway-facing model id."""
        return self.model.id

    @property
    def upstream_name(self) -> str:
        """The model name sent to the provider adapter."""
        return self.model.upstream_name
