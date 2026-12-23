"""Build pick-vs-opponent Meta-Labeling dataset strictly from Model 1 OOF predictions."""

import logging

import polars as pl
from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.config import settings
from src.features.pick_perspective import META_FEATURE_COLUMNS, orient_dataframe_to_picks
from src.ingestion.db import get_engine

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def persist_meta_dataset(engine: Engine, meta_df: pl.DataFrame) -> int:
    """Atomically store the Meta-Labeling dataset in gold.meta_training_dataset."""
    feature_cols_sql = ",\n        ".join(
        f"{col} DOUBLE PRECISION"
        if not col.endswith(("_is_home", "_is_back_to_back", "_last_4_days", "_altitude_away"))
        else f"{col} INTEGER NOT NULL"
        for col in META_FEATURE_COLUMNS
    )
    ddl = f"""
    CREATE TABLE IF NOT EXISTS gold.meta_training_dataset (
        game_id VARCHAR(16) NOT NULL,
        season VARCHAR(10) NOT NULL,
        game_date DATE NOT NULL,
        picked_team_id BIGINT NOT NULL,
        picked_team VARCHAR(10) NOT NULL,
        opponent_team_id BIGINT NOT NULL,
        opponent_team VARCHAR(10) NOT NULL,
        is_model1_favorite BOOLEAN NOT NULL,
        y_meta INTEGER NOT NULL,
        {feature_cols_sql},
        PRIMARY KEY (game_id, picked_team_id)
    );
    CREATE INDEX IF NOT EXISTS idx_gold_meta_season_date
        ON gold.meta_training_dataset (season, game_date);
    """

    cols = [
        "game_id",
        "season",
        "game_date",
        "picked_team_id",
        "picked_team",
        "opponent_team_id",
        "opponent_team",
        "is_model1_favorite",
        "y_meta",
        *META_FEATURE_COLUMNS,
    ]
    placeholders = ", ".join(f":{col}" for col in cols)
    col_list = ", ".join(cols)
    insert_sql = text(
        f"INSERT INTO gold.meta_training_dataset ({col_list}) VALUES ({placeholders})"
    )

    rows = meta_df.select(cols).to_dicts()
    with engine.begin() as conn:
        for stmt in ddl.split(";"):
            cleaned = stmt.strip()
            if cleaned:
                conn.execute(text(cleaned))
        conn.execute(text("TRUNCATE TABLE gold.meta_training_dataset"))
        for idx in range(0, len(rows), 1000):
            conn.execute(insert_sql, rows[idx : idx + 1000])
    return len(rows)


def build_and_save_meta_dataset(
    engine: Engine | None = None,
    include_underdog: bool = True,
) -> dict[str, object]:
    """Join OOF predictions with Gold matchup features and write pick-perspective dataset."""
    db_engine = engine or get_engine()
    query = """
    SELECT
        m.*,
        o.prob_home_win
    FROM gold.model1_oof_predictions o
    INNER JOIN gold.matchup_features m
        ON o.game_id = m.game_id
    WHERE NOT m.is_scheduled
      AND m.home_win IS NOT NULL
    ORDER BY m.game_date ASC, m.game_id ASC
    """
    with db_engine.connect() as conn:
        joined_df = pl.read_database(query=query, connection=conn)

    if joined_df.is_empty():
        raise RuntimeError(
            "No OOF predictions found. Run `python -m src.training.train_model1` first."
        )

    meta_df = orient_dataframe_to_picks(
        joined_df,
        prob_home_col="prob_home_win",
        include_underdog=include_underdog,
    )
    if meta_df["y_meta"].null_count() > 0:
        raise RuntimeError("Target y_meta contains NULL values.")

    n_rows = persist_meta_dataset(db_engine, meta_df)
    fav_df = meta_df.filter(pl.col("is_model1_favorite"))
    fav_fail_rate = float(fav_df["y_meta"].mean())

    logger.info(
        "Built gold.meta_training_dataset: %d rows (%d favorite picks, fail_rate=%.4f).",
        n_rows,
        len(fav_df),
        fav_fail_rate,
    )
    return {
        "rows_total": n_rows,
        "favorite_rows": len(fav_df),
        "favorite_fail_rate": fav_fail_rate,
    }


def main() -> None:
    build_and_save_meta_dataset(include_underdog=True)


if __name__ == "__main__":
    main()
