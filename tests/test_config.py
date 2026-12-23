"""Unit tests for centralized configuration settings."""

from src.config import Settings


def test_settings_default_urls() -> None:
    cfg = Settings(
        _env_file=None,
        postgres_user="u1",
        postgres_password="p@ss",
        postgres_host="db.local",
        postgres_port=5433,
        postgres_db="nba_db",
        mlflow_db="mlflow_test",
    )
    assert cfg.database_url == "postgresql+psycopg://u1:p%40ss@db.local:5433/nba_db"
    assert cfg.mlflow_database_url == "postgresql+psycopg://u1:p%40ss@db.local:5433/mlflow_test"
    assert cfg.mlflow_base_model_name == "nba_base_model"
    assert cfg.mlflow_gatekeeper_model_name == "nba_gatekeeper_model"
