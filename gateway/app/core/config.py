"""Application settings loaded from the environment."""

from decimal import Decimal
from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration.

    Required secrets (``MASTER_ENCRYPTION_KEY``, ``ADMIN_BOOTSTRAP_KEY``) have no
    defaults so the process fails fast with a validation error when they are
    missing.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    environment: str = "local"
    log_level: str = "INFO"

    database_url: str = Field(
        default="postgresql+asyncpg://gateway:gateway@localhost:5432/gateway",
        repr=False,
    )
    redis_url: str = Field(default="redis://localhost:6379/0", repr=False)

    master_encryption_key: SecretStr = Field(min_length=32)
    admin_bootstrap_key: SecretStr = Field(min_length=16)

    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None

    default_timeout_s: float = Field(default=30.0, gt=0)
    store_prompts: bool = False
    metrics_enabled: bool = True

    # Every Redis-backed feature is optional: when Redis is unavailable the
    # gateway keeps serving and the feature either fails open (rate limits,
    # budgets, idempotency) or falls back to its in-memory implementation.
    redis_enabled: bool = True
    redis_socket_timeout_s: float = Field(default=1.0, gt=0)

    rate_limit_enabled: bool = True
    rate_limit_fail_open: bool = True
    rate_limit_key_prefix: str = "gw:rl"

    budget_enabled: bool = True
    budget_daily_usd: Decimal | None = Field(default=None, ge=0)
    budget_monthly_usd: Decimal | None = Field(default=None, ge=0)
    budget_alert_fraction: float = Field(default=0.8, gt=0, le=1)
    budget_key_prefix: str = "gw:budget"
    budget_reconciliation_interval_s: int = Field(default=900, ge=0)

    idempotency_enabled: bool = True
    idempotency_ttl_s: int = Field(default=86_400, gt=0)
    idempotency_key_prefix: str = "gw:idem"

    response_cache_enabled: bool = True
    response_cache_ttl_s: int = Field(default=300, gt=0)
    response_cache_key_prefix: str = "gw:cache"

    circuit_breaker_key_prefix: str = "gw:cb"
    circuit_breaker_failure_threshold: int = Field(default=5, ge=1)
    circuit_breaker_window_s: float = Field(default=60.0, gt=0)
    circuit_breaker_cooldown_s: float = Field(default=30.0, ge=0)

    latency_window_size: int = Field(default=256, ge=1)

    stream_heartbeat_s: float = Field(default=15.0, gt=0)

    max_request_body_bytes: int = Field(default=1_000_000, gt=0)
    cors_allowed_origins: list[str] = Field(default_factory=list)
    trusted_hosts: list[str] = Field(default_factory=list)
    security_headers_enabled: bool = True


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings instance."""
    return Settings()
