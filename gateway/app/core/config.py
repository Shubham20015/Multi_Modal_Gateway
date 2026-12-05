"""Application settings loaded from the environment."""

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


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings instance."""
    return Settings()
