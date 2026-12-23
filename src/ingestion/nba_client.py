"""Shared nba_api client with rate limiting, retries, and Pydantic validation."""

import logging
import math
import random
import time
from collections.abc import Callable
from datetime import date, datetime
from typing import TypeVar

from nba_api.stats.endpoints import leaguegamefinder, playergamelogs, scoreboardv3

from src.config import settings
from src.ingestion.schemas import PlayerBoxscoreRaw, ScheduleGameRaw, TeamGameRaw

logger = logging.getLogger(__name__)

T = TypeVar("T")


def season_str_for_date(target_date: date) -> str:
    """Return NBA season label (e.g. '2025-26') for a given calendar date."""
    start_year = target_date.year if target_date.month >= 9 else target_date.year - 1
    return f"{start_year}-{str(start_year + 1)[-2:]}"


def season_from_season_id(season_id: str | None, fallback_date: date) -> str:
    """Derive 'YYYY-YY' season string from nba_api SEASON_ID (e.g. '22025' -> '2025-26')."""
    if season_id and len(season_id) >= 5 and season_id[1:5].isdigit():
        start_year = int(season_id[1:5])
        return f"{start_year}-{str(start_year + 1)[-2:]}"
    return season_str_for_date(fallback_date)


def get_target_seasons(
    n_completed: int = settings.nba_seasons_backfill,
    include_current: bool = True,
    reference_date: date | None = None,
) -> list[str]:
    """Return chronological list of the last N completed NBA seasons (plus current if active)."""
    today = reference_date or date.today()
    current_start = today.year if today.month >= 9 else today.year - 1
    # If we are in Oct-Jun of an active season, current_start is the ongoing season;
    # the most recently completed regular season started at current_start - 1 (or current_start if Jul-Aug).
    if today.month in (7, 8, 9):
        last_completed_start = today.year - 1
        has_current = False
    else:
        last_completed_start = current_start - 1
        has_current = include_current

    seasons = [
        f"{yr}-{str(yr + 1)[-2:]}"
        for yr in range(last_completed_start - n_completed + 1, last_completed_start + 1)
    ]
    if has_current:
        seasons.append(f"{current_start}-{str(current_start + 1)[-2:]}")
    return seasons


def _is_missing(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return False


def _opt_int(value: object) -> int | None:
    return None if _is_missing(value) else int(float(value))


def _opt_float(value: object) -> float | None:
    return None if _is_missing(value) else float(value)


def _parse_date(value: object) -> date:
    text = str(value).strip()[:10]
    return date.fromisoformat(text)


def call_with_retry(
    func: Callable[[], T],
    description: str,
    max_retries: int = 4,
    base_backoff: float = 2.0,
    rate_limit_delay: float | None = None,
) -> T:
    """Execute an API call with rate-limit sleep and exponential backoff retries."""
    delay = settings.nba_api_delay_seconds if rate_limit_delay is None else rate_limit_delay
    last_exc: Exception | None = None

    for attempt in range(max_retries + 1):
        if delay > 0:
            time.sleep(delay + random.uniform(0.0, 0.3))
        try:
            return func()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt == max_retries:
                break
            sleep_for = base_backoff * (2**attempt) + random.uniform(0.0, 0.5)
            logger.warning(
                "Attempt %d/%d failed for %s (%s). Retrying in %.1fs...",
                attempt + 1,
                max_retries + 1,
                description,
                exc,
                sleep_for,
            )
            time.sleep(sleep_for)

    raise RuntimeError(f"Failed {description} after {max_retries + 1} attempts") from last_exc


def fetch_team_games(
    season: str | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
    timeout: int = 45,
) -> list[TeamGameRaw]:
    """Fetch completed team-level regular season box scores from LeagueGameFinder."""
    df_from = date_from.strftime("%m/%d/%Y") if date_from else ""
    df_to = date_to.strftime("%m/%d/%Y") if date_to else ""

    def _query():
        endpoint = leaguegamefinder.LeagueGameFinder(
            player_or_team_abbreviation="T",
            season_nullable=season or "",
            season_type_nullable="Regular Season",
            league_id_nullable="00",
            date_from_nullable=df_from,
            date_to_nullable=df_to,
            timeout=timeout,
        )
        return endpoint.get_data_frames()[0]

    desc = f"LeagueGameFinder(season={season}, from={df_from}, to={df_to})"
    df = call_with_retry(_query, description=desc)

    records: list[TeamGameRaw] = []
    for row in df.to_dict("records"):
        wl = row.get("WL")
        if wl not in ("W", "L"):
            continue
        game_dt = _parse_date(row["GAME_DATE"])
        season_id = str(row["SEASON_ID"])
        resolved_season = season or season_from_season_id(season_id, game_dt)
        records.append(
            TeamGameRaw(
                game_id=str(row["GAME_ID"]),
                team_id=int(row["TEAM_ID"]),
                season_id=season_id,
                season=resolved_season,
                team_abbreviation=str(row["TEAM_ABBREVIATION"]),
                team_name=str(row["TEAM_NAME"]),
                game_date=game_dt,
                matchup=str(row["MATCHUP"]),
                wl=wl,
                min=_opt_int(row.get("MIN")) or 0,
                pts=_opt_int(row.get("PTS")) or 0,
                fgm=_opt_int(row.get("FGM")),
                fga=_opt_int(row.get("FGA")),
                fg_pct=_opt_float(row.get("FG_PCT")),
                fg3m=_opt_int(row.get("FG3M")),
                fg3a=_opt_int(row.get("FG3A")),
                fg3_pct=_opt_float(row.get("FG3_PCT")),
                ftm=_opt_int(row.get("FTM")),
                fta=_opt_int(row.get("FTA")),
                ft_pct=_opt_float(row.get("FT_PCT")),
                oreb=_opt_int(row.get("OREB")),
                dreb=_opt_int(row.get("DREB")),
                reb=_opt_int(row.get("REB")),
                ast=_opt_int(row.get("AST")),
                stl=_opt_int(row.get("STL")),
                blk=_opt_int(row.get("BLK")),
                tov=_opt_int(row.get("TOV")),
                pf=_opt_int(row.get("PF")),
                plus_minus=_opt_float(row.get("PLUS_MINUS")),
            )
        )
    return records


def fetch_player_boxscores(
    season: str | None = None,
    date_from: date | None = None,
    date_to: date | None = None,
    timeout: int = 60,
) -> list[PlayerBoxscoreRaw]:
    """Fetch completed player-level regular season box scores from PlayerGameLogs."""
    df_from = date_from.strftime("%m/%d/%Y") if date_from else ""
    df_to = date_to.strftime("%m/%d/%Y") if date_to else ""

    def _query():
        endpoint = playergamelogs.PlayerGameLogs(
            season_nullable=season or "",
            season_type_nullable="Regular Season",
            league_id_nullable="00",
            date_from_nullable=df_from,
            date_to_nullable=df_to,
            timeout=timeout,
        )
        return endpoint.get_data_frames()[0]

    desc = f"PlayerGameLogs(season={season}, from={df_from}, to={df_to})"
    df = call_with_retry(_query, description=desc)

    records: list[PlayerBoxscoreRaw] = []
    for row in df.to_dict("records"):
        wl = row.get("WL")
        if wl not in ("W", "L"):
            continue
        game_dt = _parse_date(row["GAME_DATE"])
        resolved_season = str(row.get("SEASON_YEAR") or season or season_str_for_date(game_dt))
        records.append(
            PlayerBoxscoreRaw(
                game_id=str(row["GAME_ID"]),
                player_id=int(row["PLAYER_ID"]),
                player_name=str(row["PLAYER_NAME"]),
                team_id=int(row["TEAM_ID"]),
                team_abbreviation=str(row["TEAM_ABBREVIATION"]),
                season=resolved_season,
                game_date=game_dt,
                matchup=str(row["MATCHUP"]),
                wl=wl,
                min=_opt_float(row.get("MIN")) or 0.0,
                pts=_opt_int(row.get("PTS")) or 0,
                fgm=_opt_int(row.get("FGM")),
                fga=_opt_int(row.get("FGA")),
                fg_pct=_opt_float(row.get("FG_PCT")),
                fg3m=_opt_int(row.get("FG3M")),
                fg3a=_opt_int(row.get("FG3A")),
                fg3_pct=_opt_float(row.get("FG3_PCT")),
                ftm=_opt_int(row.get("FTM")),
                fta=_opt_int(row.get("FTA")),
                ft_pct=_opt_float(row.get("FT_PCT")),
                oreb=_opt_int(row.get("OREB")),
                dreb=_opt_int(row.get("DREB")),
                reb=_opt_int(row.get("REB")),
                ast=_opt_int(row.get("AST")),
                tov=_opt_int(row.get("TOV")),
                stl=_opt_int(row.get("STL")),
                blk=_opt_int(row.get("BLK")),
                pf=_opt_int(row.get("PF")),
                plus_minus=_opt_float(row.get("PLUS_MINUS")),
                nba_fantasy_pts=_opt_float(row.get("NBA_FANTASY_PTS")),
            )
        )
    return records


def fetch_schedule_for_date(target_date: date, timeout: int = 30) -> list[ScheduleGameRaw]:
    """Fetch scheduled NBA games for a target date via ScoreboardV3."""
    date_str = target_date.isoformat()

    def _query() -> dict:
        endpoint = scoreboardv3.ScoreboardV3(
            game_date=date_str,
            league_id="00",
            timeout=timeout,
        )
        return endpoint.get_dict()

    payload = call_with_retry(_query, description=f"ScoreboardV3(date={date_str})")
    games = payload.get("scoreboard", {}).get("games", [])

    records: list[ScheduleGameRaw] = []
    for game in games:
        home = game.get("homeTeam", {})
        away = game.get("awayTeam", {})
        if not home.get("teamId") or not away.get("teamId"):
            continue
        raw_time = game.get("gameTimeUTC")
        game_time_utc = (
            datetime.fromisoformat(raw_time.replace("Z", "+00:00")) if raw_time else None
        )
        records.append(
            ScheduleGameRaw(
                game_id=str(game["gameId"]),
                game_date=target_date,
                game_time_utc=game_time_utc,
                home_team_id=int(home["teamId"]),
                home_team_tricode=str(home["teamTricode"]),
                away_team_id=int(away["teamId"]),
                away_team_tricode=str(away["teamTricode"]),
                game_status=int(game.get("gameStatus", 1)),
                game_status_text=str(game.get("gameStatusText") or "Scheduled"),
            )
        )
    return records
