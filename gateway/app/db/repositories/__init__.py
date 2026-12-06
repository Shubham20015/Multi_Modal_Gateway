"""Database-backed implementations of the shared service protocols.

``DatabaseModelRegistry`` and ``DatabasePricingTable`` expose the synchronous
protocols from :mod:`app.core.interfaces` over Postgres, while
``seed_from_yaml`` loads the static catalogues into the database idempotently.
"""

from app.db.repositories.pricing import (
    DEFAULT_PRICING_PATH,
    DatabasePricingTable,
    PricingNotLoadedError,
    load_pricing_yaml,
    seed_pricing,
)
from app.db.repositories.registry import (
    DEFAULT_MODELS_PATH,
    DatabaseModelRegistry,
    RegistryNotLoadedError,
    SeedResult,
    seed_from_yaml,
)

__all__ = [
    "DEFAULT_MODELS_PATH",
    "DEFAULT_PRICING_PATH",
    "DatabaseModelRegistry",
    "DatabasePricingTable",
    "PricingNotLoadedError",
    "RegistryNotLoadedError",
    "SeedResult",
    "load_pricing_yaml",
    "seed_from_yaml",
    "seed_pricing",
]
