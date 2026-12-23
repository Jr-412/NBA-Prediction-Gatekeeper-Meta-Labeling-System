"""Sequential point-in-time NBA Elo rating calculation using Polars."""

import logging

import polars as pl
from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.config import settings
from src.ingestion.db import get_engine

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

BASE_ELO = 1500.0
K_FACTOR = 20.0
HOME_ADVANTAGE = 100.0
SEASON_CARRYOVER = 0.75


def _regress_elo_for_new_season(
    team_elo: dict[int, float],
    team_last_season: dict[int, str],
    team_id: int,
    season: str,
    base_elo: float,
    carryover: float,
) -> float:
    """Return pre-game Elo applying between-season mean reversion when season changes."""
    if team_id not in team_elo:
        return base_elo
    current = team_elo[team_id]
    if team_last_season.get(team_id) != season:
        return carryover * current + (1.0 - carryover) * base_elo
    return current


def compute_elo_history(
    games_df: pl.DataFrame,
    base_elo: float = BASE_ELO,
    k_factor: float = K_FACTOR,
    home_advantage: float = HOME_ADVANTAGE,
    season_carryover: float = SEASON_CARRYOVER,
) -> pl.DataFrame:
    """Compute strict chronological pre-game and post-game Elo ratings per (game_id, team_id).

    Deduplicates to one perspective row per `game_id` (preferring the home team when present;
    neutral-site games have `is_home = False` for both teams and use zero home advantage).
    """
    unique_games = (
        games_df.select(
            [
                "game_id",
                "season",
                "game_date",
                "team_id",
                "opponent_team_id",
                "is_home",
                "pts",
                "opp_pts",
            ]
        )
        .sort(["game_date", "game_id", "is_home", "team_id"], descending=[False, False, True, False])
        .unique(subset=["game_id"], keep="first", maintain_order=True)
    )

    team_elo: dict[int, float] = {}
    team_last_season: dict[int, str] = {}
    output_rows: list[dict[str, object]] = []

    for row in unique_games.iter_rows(named=True):
        game_id = str(row["game_id"])
        season = str(row["season"])
        game_date = row["game_date"]
        team_a_id = int(row["team_id"])
        team_b_id = int(row["opponent_team_id"])
        team_a_is_home = bool(row["is_home"])
        team_a_pts = int(row["pts"])
        team_b_pts = int(row["opp_pts"])
        hca = home_advantage if team_a_is_home else 0.0

        team_a_pre = _regress_elo_for_new_season(
            team_elo, team_last_season, team_a_id, season, base_elo, season_carryover
        )
        team_b_pre = _regress_elo_for_new_season(
            team_elo, team_last_season, team_b_id, season, base_elo, season_carryover
        )

        expected_a = 1.0 / (1.0 + 10.0 ** ((team_b_pre - (team_a_pre + hca)) / 400.0))
        actual_a = 1.0 if team_a_pts > team_b_pts else 0.0
        margin = abs(team_a_pts - team_b_pts)
        elo_diff_winner = (
            (team_a_pre + hca - team_b_pre)
            if team_a_pts > team_b_pts
            else (team_b_pre - (team_a_pre + hca))
        )
        mov_multiplier = ((margin + 3.0) ** 0.8) / (7.5 + 0.006 * elo_diff_winner)
        delta = k_factor * mov_multiplier * (actual_a - expected_a)

        team_a_post = team_a_pre + delta
        team_b_post = team_b_pre - delta

        team_elo[team_a_id] = team_a_post
        team_elo[team_b_id] = team_b_post
        team_last_season[team_a_id] = season
        team_last_season[team_b_id] = season

        output_rows.append(
            {
                "game_id": game_id,
                "team_id": team_a_id,
                "season": season,
                "game_date": game_date,
                "elo_pre_game": round(team_a_pre, 4),
                "elo_post_game": round(team_a_post, 4),
            }
        )
        output_rows.append(
            {
                "game_id": game_id,
                "team_id": team_b_id,
                "season": season,
                "game_date": game_date,
                "elo_pre_game": round(team_b_pre, 4),
                "elo_post_game": round(team_b_post, 4),
            }
        )

    return pl.DataFrame(
        output_rows,
        schema={
            "game_id": pl.String,
            "team_id": pl.Int64,
            "season": pl.String,
            "game_date": pl.Date,
            "elo_pre_game": pl.Float64,
            "elo_post_game": pl.Float64,
        },
    )


def ensure_elo_table(engine: Engine) -> None:
    """Create silver.team_elo_history table idempotently if it does not exist."""
    ddl = """
    CREATE TABLE IF NOT EXISTS silver.team_elo_history (
        game_id VARCHAR(16) NOT NULL,
        team_id BIGINT NOT NULL,
        season VARCHAR(10) NOT NULL,
        game_date DATE NOT NULL,
        elo_pre_game DOUBLE PRECISION NOT NULL,
        elo_post_game DOUBLE PRECISION NOT NULL,
        PRIMARY KEY (game_id, team_id)
    );
    CREATE INDEX IF NOT EXISTS idx_silver_elo_team_date
        ON silver.team_elo_history (team_id, game_date, game_id);
    """
    with engine.begin() as conn:
        for stmt in ddl.split(";"):
            cleaned = stmt.strip()
            if cleaned:
                conn.execute(text(cleaned))


def persist_elo_history(engine: Engine, elo_df: pl.DataFrame, chunk_size: int = 1000) -> int:
    """Atomically replace silver.team_elo_history with newly computed ratings."""
    ensure_elo_table(engine)
    rows = elo_df.to_dicts()
    insert_sql = text(
        """
        INSERT INTO silver.team_elo_history (
            game_id, team_id, season, game_date, elo_pre_game, elo_post_game
        ) VALUES (
            :game_id, :team_id, :season, :game_date, :elo_pre_game, :elo_post_game
        )
        """
    )
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE TABLE silver.team_elo_history"))
        for idx in range(0, len(rows), chunk_size):
            conn.execute(insert_sql, rows[idx : idx + chunk_size])
    return len(rows)


def build_and_save_elo(engine: Engine | None = None) -> int:
    """Load silver.stg_games via Polars, compute sequential Elo, and persist to silver."""
    db_engine = engine or get_engine()
    query = """
    SELECT game_id, season, game_date, team_id, opponent_team_id, is_home, pts, opp_pts
    FROM silver.stg_games
    ORDER BY game_date ASC, game_id ASC
    """
    with db_engine.connect() as conn:
        games_df = pl.read_database(query=query, connection=conn)

    elo_df = compute_elo_history(games_df)
    count = persist_elo_history(db_engine, elo_df)
    logger.info("Sequential Elo history persisted: %d team-game rows.", count)
    return count


def main() -> None:
    build_and_save_elo()


if __name__ == "__main__":
    main()
