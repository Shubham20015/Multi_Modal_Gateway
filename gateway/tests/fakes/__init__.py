"""Shared test doubles for every service Protocol."""

from tests.fakes.provider import DEFAULT_RESULT, FakeProvider, make_result
from tests.fakes.services import (
    FakeCircuitBreaker,
    FakeCredentialResolver,
    FakeEventSink,
    FakeLatencyStats,
    FakeModelRegistry,
    FakePricingTable,
    model_info,
)

__all__ = [
    "DEFAULT_RESULT",
    "FakeCircuitBreaker",
    "FakeCredentialResolver",
    "FakeEventSink",
    "FakeLatencyStats",
    "FakeModelRegistry",
    "FakePricingTable",
    "FakeProvider",
    "make_result",
    "model_info",
]
