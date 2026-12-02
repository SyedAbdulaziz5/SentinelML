"""Application settings, read from environment variables or a local .env file."""

from enum import StrEnum
from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Environment(StrEnum):
    LOCAL = "local"
    TEST = "test"
    PRODUCTION = "production"


class LogLevel(StrEnum):
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


class StorageSettings(BaseSettings):
    """Local paths. Separate so that data and training tools need no database password.

    Every variable is prefixed with SENTINELML_, for example SENTINELML_DATA_DIR.
    """

    model_config = SettingsConfigDict(
        env_prefix="SENTINELML_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    data_dir: Path = Path("data")
    artifact_dir: Path = Path("artifacts")


class Settings(StorageSettings):
    """Full application settings."""

    environment: Environment = Environment.LOCAL
    log_level: LogLevel = LogLevel.INFO

    postgres_host: str = "127.0.0.1"
    postgres_port: int = Field(default=55432, ge=1, le=65535)
    postgres_db: str = "sentinelml"
    postgres_user: str = "sentinelml"
    # No default: a missing password must fail at startup, not fall back to a known value.
    postgres_password: SecretStr


@lru_cache
def get_settings() -> Settings:
    """Return the settings, loaded once per process."""
    return Settings()
