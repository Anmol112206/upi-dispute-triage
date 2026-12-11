"""Typed application configuration using pydantic-settings."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and optional .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_env: Literal["development", "staging", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"

    gemini_api_key: SecretStr
    database_url: SecretStr

    tier1_model: str = "gemini-2.5-flash-lite"
    tier2_model: str = "gemini-2.5-pro"
    stream_model: str = "gemini-2.5-flash-lite"
    tier1_thinking_budget: int | None = Field(default=0, ge=-1)
    tier2_thinking_budget: int | None = Field(default=512, ge=-1)
    stream_thinking_budget: int | None = Field(default=0, ge=-1)
    prompt_version: str = "v1.0"

    # Admission Control (TPM Bucket + AIMD)
    tpm_budget: int = Field(default=250_000, ge=1)
    initial_concurrency: int = Field(default=6, ge=1)
    min_concurrency: int = Field(default=2, ge=1)
    max_concurrency: int = Field(default=16, ge=1)
    admission_wait_timeout_s: float = Field(default=5.0, gt=0.0)
    aimd_success_threshold: int = Field(default=10, ge=1)

    # HTTP / LLM Timeouts, Temperatures & Retry Budgets
    llm_connect_timeout_s: float = Field(default=5.0, gt=0.0)
    llm_read_timeout_s: float = Field(default=20.0, gt=0.0)
    llm_write_timeout_s: float = Field(default=5.0, gt=0.0)
    llm_pool_timeout_s: float = Field(default=5.0, gt=0.0)
    llm_max_retries: int = Field(default=2, ge=0)
    llm_retry_base_delay_s: float = Field(default=0.5, gt=0.0)
    llm_retry_max_delay_s: float = Field(default=4.0, gt=0.0)
    llm_extract_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_stream_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    error_retry_after_s: int = Field(default=2, ge=1)

    # Database Pooling, Streaming & Readiness
    db_pool_size: int = Field(default=5, ge=1)
    db_max_overflow: int = Field(default=5, ge=0)
    db_schema_timeout_s: float = Field(default=3.0, gt=0.0)
    stream_heartbeat_interval_s: float = Field(default=8.0, gt=0.0)
    db_readiness_timeout_s: float = Field(default=2.0, gt=0.0)

    # Domain Business Rules
    high_value_escalation_inr: float = Field(default=5000.0, gt=0.0)

    # INR Cost Accounting (USD per 1M tokens: input, cached_input, output)
    usd_to_inr: float = Field(default=85.0, gt=0.0)
    tier1_input_usd_per_1m: float = Field(default=0.10, ge=0.0)
    tier1_cached_usd_per_1m: float = Field(default=0.025, ge=0.0)
    tier1_output_usd_per_1m: float = Field(default=0.40, ge=0.0)
    tier2_input_usd_per_1m: float = Field(default=1.25, ge=0.0)
    tier2_cached_usd_per_1m: float = Field(default=0.3125, ge=0.0)
    tier2_output_usd_per_1m: float = Field(default=10.00, ge=0.0)

    @field_validator("database_url", mode="before")
    @classmethod
    def normalize_database_url(cls, value: str | SecretStr) -> str | SecretStr:
        """Normalize postgres:// and postgresql:// URLs to postgresql+asyncpg://."""
        raw = value.get_secret_value() if isinstance(value, SecretStr) else str(value)
        stripped = raw.strip()
        if not stripped:
            raise ValueError("DATABASE_URL must not be empty")
        if stripped.startswith("postgres://"):
            normalized = "postgresql+asyncpg://" + stripped[len("postgres://") :]
        elif stripped.startswith("postgresql://"):
            normalized = "postgresql+asyncpg://" + stripped[len("postgresql://") :]
        else:
            normalized = stripped
        return SecretStr(normalized) if isinstance(value, SecretStr) else normalized

    @field_validator("gemini_api_key")
    @classmethod
    def validate_gemini_api_key(cls, value: SecretStr) -> SecretStr:
        """Ensure GEMINI_API_KEY is non-empty."""
        if not value.get_secret_value().strip():
            raise ValueError("GEMINI_API_KEY must not be empty")
        return value

    def get_database_url(self) -> str:
        """Return plain normalized database DSN for SQLAlchemy engine creation."""
        return self.database_url.get_secret_value()

    def get_gemini_api_key(self) -> str:
        """Return plain Gemini API key for SDK client initialization."""
        return self.gemini_api_key.get_secret_value()

    def get_cors_origins(self) -> list[str]:
        """Parse comma-separated CORS origins from env."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached Settings singleton for dependency injection."""
    return Settings()
