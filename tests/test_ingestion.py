"""Unit tests for Phase 2 ingestion schemas, parsing, retry logic, and client helpers."""

from datetime import UTC, date, datetime
from unittest.mock import patch

import pytest

from src.ingestion.injuries import normalize_team_abbreviation, parse_espn_injuries_payload
from src.ingestion.nba_client import (
    call_with_retry,
    get_target_seasons,
    season_from_season_id,
    season_str_for_date,
)
from src.ingestion.schemas import (
    InjuryReportRaw,
    PlayerBoxscoreRaw,
    ScheduleGameRaw,
    TeamGameRaw,
)


def test_team_game_raw_valid() -> None:
    game = TeamGameRaw(
        game_id="0022501188",
        team_id=1610612765,
        season_id="22025",
        season="2025-26",
        team_abbreviation="DET",
        team_name="Detroit Pistons",
        game_date=date(2026, 4, 12),
        matchup="DET @ IND",
        wl="W",
        min=240,
        pts=133,
        fg_pct=0.562,
    )
    assert game.wl == "W"
    assert game.pts == 133


def test_player_boxscore_and_schedule_contracts() -> None:
    player = PlayerBoxscoreRaw(
        game_id="0022501193",
        player_id=1642948,
        player_name="Ryan Nembhard",
        team_id=1610612742,
        team_abbreviation="DAL",
        season="2025-26",
        game_date=date(2026, 4, 12),
        matchup="DAL vs. CHI",
        wl="W",
        min=38.3,
        pts=15,
    )
    sched = ScheduleGameRaw(
        game_id="0022600410",
        game_date=date(2026, 12, 21),
        home_team_id=1610612766,
        home_team_tricode="CHA",
        away_team_id=1610612755,
        away_team_tricode="PHI",
        game_status=1,
        game_status_text="7:00 pm ET",
    )
    assert player.min == pytest.approx(38.3)
    assert sched.home_team_tricode == "CHA"


def test_injury_status_normalization_and_validation() -> None:
    now = datetime(2026, 12, 21, 17, 0, tzinfo=UTC)
    row = InjuryReportRaw(
        report_date=date(2026, 12, 21),
        fetched_at=now,
        source="espn",
        team_abbreviation="LAL",
        player_name="Anthony Davis",
        status="questionable",
        detail="Knee soreness",
    )
    assert row.status == "Questionable"

    with pytest.raises(ValueError, match="Unsupported injury status"):
        InjuryReportRaw(
            report_date=date(2026, 12, 21),
            fetched_at=now,
            source="espn",
            team_abbreviation="LAL",
            player_name="Anthony Davis",
            status="Retired",  # type: ignore[arg-type]
        )


def test_season_helpers() -> None:
    assert season_str_for_date(date(2026, 12, 21)) == "2026-27"
    assert season_str_for_date(date(2026, 4, 12)) == "2025-26"
    assert season_from_season_id("22024", date(2024, 11, 1)) == "2024-25"
    assert get_target_seasons(n_completed=5, include_current=True, reference_date=date(2026, 12, 21)) == [
        "2021-22",
        "2022-23",
        "2023-24",
        "2024-25",
        "2025-26",
        "2026-27",
    ]
    assert get_target_seasons(n_completed=5, include_current=False, reference_date=date(2026, 12, 21)) == [
        "2021-22",
        "2022-23",
        "2023-24",
        "2024-25",
        "2025-26",
    ]


def test_espn_injury_parsing_and_tricode_normalization() -> None:
    assert normalize_team_abbreviation("gs") == "GSW"
    assert normalize_team_abbreviation("UTAH") == "UTA"
    assert normalize_team_abbreviation("WSH") == "WAS"

    payload = {
        "injuries": [
            {
                "displayName": "Golden State Warriors",
                "injuries": [
                    {
                        "status": "Out",
                        "shortComment": "Left ankle sprain",
                        "athlete": {
                            "displayName": "Stephen Curry",
                            "team": {"abbreviation": "GS"},
                        },
                    }
                ],
            }
        ]
    }
    now = datetime(2026, 12, 21, 18, 0, tzinfo=UTC)
    parsed = parse_espn_injuries_payload(payload, report_date=date(2026, 12, 21), fetched_at=now)
    assert len(parsed) == 1
    assert parsed[0].team_abbreviation == "GSW"
    assert parsed[0].player_name == "Stephen Curry"
    assert parsed[0].status == "Out"


def test_call_with_retry_recovers_and_raises() -> None:
    attempts = {"count": 0}

    def flaky() -> str:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise TimeoutError("temporary timeout")
        return "ok"

    with patch("src.ingestion.nba_client.time.sleep"):
        assert call_with_retry(flaky, "flaky-test", max_retries=3, rate_limit_delay=0.0) == "ok"
        assert attempts["count"] == 3

        def always_fail() -> None:
            raise ConnectionError("down")

        with pytest.raises(RuntimeError, match="Failed fail-test"):
            call_with_retry(always_fail, "fail-test", max_retries=2, rate_limit_delay=0.0)
