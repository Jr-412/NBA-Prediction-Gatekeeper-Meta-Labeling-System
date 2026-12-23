"""Pydantic v2 data contracts for Bronze layer ingestion."""

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class TeamGameRaw(BaseModel):
    """Contract for a team-level NBA game box score row."""

    model_config = ConfigDict(str_strip_whitespace=True)

    game_id: str = Field(min_length=8, max_length=16)
    team_id: int = Field(gt=0)
    season_id: str = Field(min_length=4, max_length=10)
    season: str = Field(pattern=r"^\d{4}-\d{2}$")
    team_abbreviation: str = Field(min_length=2, max_length=10)
    team_name: str = Field(min_length=2, max_length=64)
    game_date: date
    matchup: str = Field(min_length=5, max_length=32)
    wl: Literal["W", "L"]
    min: int = Field(ge=0)
    pts: int = Field(ge=0)
    fgm: int | None = Field(default=None, ge=0)
    fga: int | None = Field(default=None, ge=0)
    fg_pct: float | None = Field(default=None, ge=0.0, le=1.0)
    fg3m: int | None = Field(default=None, ge=0)
    fg3a: int | None = Field(default=None, ge=0)
    fg3_pct: float | None = Field(default=None, ge=0.0, le=1.0)
    ftm: int | None = Field(default=None, ge=0)
    fta: int | None = Field(default=None, ge=0)
    ft_pct: float | None = Field(default=None, ge=0.0, le=1.0)
    oreb: int | None = Field(default=None, ge=0)
    dreb: int | None = Field(default=None, ge=0)
    reb: int | None = Field(default=None, ge=0)
    ast: int | None = Field(default=None, ge=0)
    stl: int | None = Field(default=None, ge=0)
    blk: int | None = Field(default=None, ge=0)
    tov: int | None = Field(default=None, ge=0)
    pf: int | None = Field(default=None, ge=0)
    plus_minus: float | None = None


class PlayerBoxscoreRaw(BaseModel):
    """Contract for a player-level NBA game box score row."""

    model_config = ConfigDict(str_strip_whitespace=True)

    game_id: str = Field(min_length=8, max_length=16)
    player_id: int = Field(gt=0)
    player_name: str = Field(min_length=1, max_length=128)
    team_id: int = Field(gt=0)
    team_abbreviation: str = Field(min_length=2, max_length=10)
    season: str = Field(pattern=r"^\d{4}-\d{2}$")
    game_date: date
    matchup: str = Field(min_length=5, max_length=32)
    wl: Literal["W", "L"]
    min: float = Field(ge=0.0)
    pts: int = Field(ge=0)
    fgm: int | None = Field(default=None, ge=0)
    fga: int | None = Field(default=None, ge=0)
    fg_pct: float | None = Field(default=None, ge=0.0, le=1.0)
    fg3m: int | None = Field(default=None, ge=0)
    fg3a: int | None = Field(default=None, ge=0)
    fg3_pct: float | None = Field(default=None, ge=0.0, le=1.0)
    ftm: int | None = Field(default=None, ge=0)
    fta: int | None = Field(default=None, ge=0)
    ft_pct: float | None = Field(default=None, ge=0.0, le=1.0)
    oreb: int | None = Field(default=None, ge=0)
    dreb: int | None = Field(default=None, ge=0)
    reb: int | None = Field(default=None, ge=0)
    ast: int | None = Field(default=None, ge=0)
    tov: int | None = Field(default=None, ge=0)
    stl: int | None = Field(default=None, ge=0)
    blk: int | None = Field(default=None, ge=0)
    pf: int | None = Field(default=None, ge=0)
    plus_minus: float | None = None
    nba_fantasy_pts: float | None = None


class ScheduleGameRaw(BaseModel):
    """Contract for a scheduled NBA game on a given slate date."""

    model_config = ConfigDict(str_strip_whitespace=True)

    game_id: str = Field(min_length=8, max_length=16)
    game_date: date
    game_time_utc: datetime | None = None
    home_team_id: int = Field(gt=0)
    home_team_tricode: str = Field(min_length=2, max_length=10)
    away_team_id: int = Field(gt=0)
    away_team_tricode: str = Field(min_length=2, max_length=10)
    game_status: int = Field(ge=1)
    game_status_text: str = Field(min_length=1, max_length=64)


InjuryStatus = Literal["Out", "Doubtful", "Questionable", "Probable", "Day-To-Day"]

_STATUS_NORMALIZATION = {
    "out": "Out",
    "o": "Out",
    "doubtful": "Doubtful",
    "d": "Doubtful",
    "questionable": "Questionable",
    "q": "Questionable",
    "probable": "Probable",
    "p": "Probable",
    "day-to-day": "Day-To-Day",
    "dtd": "Day-To-Day",
}


class InjuryReportRaw(BaseModel):
    """Contract for a player injury snapshot row."""

    model_config = ConfigDict(str_strip_whitespace=True)

    report_date: date
    fetched_at: datetime
    source: Literal["espn", "nba_pdf"]
    team_abbreviation: str = Field(min_length=2, max_length=10)
    player_name: str = Field(min_length=1, max_length=128)
    status: InjuryStatus
    detail: str | None = None

    @field_validator("status", mode="before")
    @classmethod
    def normalize_status(cls, value: str) -> str:
        """Normalize raw injury status labels from ESPN or NBA PDF reports."""
        if not isinstance(value, str):
            raise ValueError("Injury status must be a string.")
        normalized = _STATUS_NORMALIZATION.get(value.strip().lower())
        if normalized is None:
            raise ValueError(f"Unsupported injury status: {value!r}")
        return normalized
