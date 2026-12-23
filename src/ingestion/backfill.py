"""Historical backfill script for 5 completed NBA regular seasons (+ current season)."""

import argparse
import logging

from src.config import settings
from src.ingestion.db import ensure_bronze_tables, get_engine, upsert_games, upsert_player_boxscores
from src.ingestion.nba_client import fetch_player_boxscores, fetch_team_games, get_target_seasons

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def run_backfill(
    seasons: list[str] | None = None,
    include_current: bool = True,
) -> dict[str, tuple[int, int]]:
    """Download and idempotently load team games and player box scores into Bronze."""
    engine = get_engine()
    ensure_bronze_tables(engine)

    target_seasons = seasons or get_target_seasons(
        n_completed=settings.nba_seasons_backfill,
        include_current=include_current,
    )
    logger.info("Starting Bronze backfill for seasons: %s", target_seasons)

    summary: dict[str, tuple[int, int]] = {}
    for season in target_seasons:
        team_games = fetch_team_games(season=season)
        n_games = upsert_games(engine, team_games)

        player_rows = fetch_player_boxscores(season=season)
        n_players = upsert_player_boxscores(engine, player_rows)

        summary[season] = (n_games, n_players)
        logger.info(
            "Season %s complete: %d team-game rows, %d player-boxscore rows upserted.",
            season,
            n_games,
            n_players,
        )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill historical NBA seasons into Bronze.")
    parser.add_argument(
        "--seasons",
        nargs="+",
        default=None,
        help="Explicit list of NBA seasons (e.g. 2021-22 2022-23).",
    )
    parser.add_argument(
        "--no-current",
        action="store_true",
        help="Only backfill the last N completed seasons without the ongoing season.",
    )
    args = parser.parse_args()
    run_backfill(seasons=args.seasons, include_current=not args.no_current)


if __name__ == "__main__":
    main()
