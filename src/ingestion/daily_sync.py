"""Incremental daily sync: yesterday's final box scores + today's scheduled slate."""

import argparse
import logging
from datetime import date, timedelta

from src.config import settings
from src.ingestion.db import (
    ensure_bronze_tables,
    get_engine,
    upsert_games,
    upsert_player_boxscores,
    upsert_schedule_today,
)
from src.ingestion.nba_client import (
    fetch_player_boxscores,
    fetch_schedule_for_date,
    fetch_team_games,
    season_str_for_date,
)

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def run_daily_sync(slate_date: date | None = None) -> dict[str, int]:
    """Sync yesterday's completed game/player stats and today's schedule into Bronze."""
    today = slate_date or date.today()
    yesterday = today - timedelta(days=1)
    season = season_str_for_date(yesterday)

    engine = get_engine()
    ensure_bronze_tables(engine)

    team_games = fetch_team_games(season=season, date_from=yesterday, date_to=yesterday)
    n_games = upsert_games(engine, team_games)

    player_rows = fetch_player_boxscores(season=season, date_from=yesterday, date_to=yesterday)
    n_players = upsert_player_boxscores(engine, player_rows)

    schedule = fetch_schedule_for_date(today)
    n_schedule = upsert_schedule_today(engine, schedule)

    logger.info(
        "Daily sync complete (results=%s, slate=%s): %d games, %d player rows, %d scheduled games.",
        yesterday.isoformat(),
        today.isoformat(),
        n_games,
        n_players,
        n_schedule,
    )
    return {
        "games_upserted": n_games,
        "player_boxscores_upserted": n_players,
        "schedule_upserted": n_schedule,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run daily incremental NBA sync into Bronze.")
    parser.add_argument(
        "--date",
        type=date.fromisoformat,
        default=None,
        help="Slate date in YYYY-MM-DD (defaults to today; results synced for date - 1 day).",
    )
    args = parser.parse_args()
    run_daily_sync(slate_date=args.date)


if __name__ == "__main__":
    main()
