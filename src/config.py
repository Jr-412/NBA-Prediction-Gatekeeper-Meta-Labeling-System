"""Centralized application configuration loaded from environment variables and .env."""

from functools import lru_cache
from urllib.parse import quote_plus

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings backed by environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # PostgreSQL
    postgres_user: str = "nba_user"
    postgres_password: str = "nba_password"
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "nba_gatekeeper"
    mlflow_db: str = "mlflow_db"

    # MLflow
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_base_model_name: str = "nba_base_model"
    mlflow_gatekeeper_model_name: str = "nba_gatekeeper_model"

    # Ingestion & Runtime
    nba_api_delay_seconds: float = 0.8
    nba_seasons_backfill: int = 5
    log_level: str = "INFO"

    @property
    def database_url(self) -> str:
        """Return SQLAlchemy psycopg3 connection URI for the NBA warehouse."""
        user = quote_plus(self.postgres_user)
        password = quote_plus(self.postgres_password)
        return (
            f"postgresql+psycopg://{user}:{password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    @property
    def mlflow_database_url(self) -> str:
        """Return SQLAlchemy psycopg3 connection URI for the MLflow backend database."""
        user = quote_plus(self.postgres_user)
        password = quote_plus(self.postgres_password)
        return (
            f"postgresql+psycopg://{user}:{password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.mlflow_db}"
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()


settings = get_settings()
