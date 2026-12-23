"""Critical anti-leakage unit tests for Elo and Point-in-Time rolling features."""

import sqlite3
from datetime import date

import polars as pl
import pytest

from src.features.elo import BASE_ELO, SEASON_CARRYOVER, compute_elo_history


def _sample_games_df(flip_game2_winner: bool = False) -> pl.DataFrame:
    """Create a multi-season synthetic games DataFrame including a neutral-site game."""
    g2_home_pts = 85 if flip_game2_winner else 115
    g2_away_pts = 115 if flip_game2_winner else 85

    rows = [
        # Day 1 (Game 1)
        ("G001", "2024-25", date(2024, 10, 22), 1, 2, True, 110, 100),
        ("G001", "2024-25", date(2024, 10, 22), 2, 1, False, 100, 110),
        # Day 2 (Game 2 - perturbed in counterfactual)
        ("G002", "2024-25", date(2024, 10, 24), 1, 3, True, g2_home_pts, g2_away_pts),
        ("G002", "2024-25", date(2024, 10, 24), 3, 1, False, g2_away_pts, g2_home_pts),
        # Day 2 same-day different teams (Game 3 - neutral site, both is_home=False)
        ("G003", "2024-25", date(2024, 10, 24), 4, 5, False, 102, 99),
        ("G003", "2024-25", date(2024, 10, 24), 5, 4, False, 99, 102),
        # Day 4 (Game 4 - after Day 2)
        ("G004", "2024-25", date(2024, 10, 26), 1, 2, False, 108, 105),
        ("G004", "2024-25", date(2024, 10, 26), 2, 1, True, 105, 108),
        # Next season (Game 5 - tests season carryover mean reversion)
        ("G005", "2025-26", date(2025, 10, 21), 1, 2, True, 120, 112),
        ("G005", "2025-26", date(2025, 10, 21), 2, 1, False, 112, 120),
    ]
    return pl.DataFrame(
        rows,
        schema=[
            "game_id",
            "season",
            "game_date",
            "team_id",
            "opponent_team_id",
            "is_home",
            "pts",
            "opp_pts",
        ],
        orient="row",
    )


def test_elo_counterfactual_no_leakage_and_season_reversion() -> None:
    """Changing the outcome of a game on date t must not change any pre-game Elo at <= t."""
    base_elo = compute_elo_history(_sample_games_df(flip_game2_winner=False))
    perturbed_elo = compute_elo_history(_sample_games_df(flip_game2_winner=True))

    # All 5 games (10 team-game rows) including neutral-site G003 must be present
    assert base_elo.height == 10
    assert perturbed_elo.height == 10

    # Game 1 must start at exact baseline prior 1500.0
    g1_elos = base_elo.filter(pl.col("game_id") == "G001")["elo_pre_game"].to_list()
    assert g1_elos == [BASE_ELO, BASE_ELO]

    # Pre-game Elo on or before 2024-10-24 (date of G002) must be identical
    merged = base_elo.join(
        perturbed_elo,
        on=["game_id", "team_id", "game_date"],
        suffix="_pert",
    )
    at_or_before_t = merged.filter(pl.col("game_date") <= date(2024, 10, 24))
    assert (at_or_before_t["elo_pre_game"] == at_or_before_t["elo_pre_game_pert"]).all()

    # Post-t game G004 for team 1 must reflect the different G002 outcome
    g4_team1 = merged.filter((pl.col("game_id") == "G004") & (pl.col("team_id") == 1))
    assert g4_team1["elo_pre_game"][0] != g4_team1["elo_pre_game_pert"][0]

    # Check season-start mean reversion between 2024-25 final post-Elo and 2025-26 pre-Elo
    t1_last_24 = base_elo.filter(
        (pl.col("team_id") == 1) & (pl.col("season") == "2024-25")
    ).sort("game_date")[-1, "elo_post_game"]
    t1_first_25 = base_elo.filter(
        (pl.col("team_id") == 1) & (pl.col("season") == "2025-26")
    ).sort("game_date")[0, "elo_pre_game"]
    expected_reverted = round(SEASON_CARRYOVER * t1_last_24 + (1.0 - SEASON_CARRYOVER) * BASE_ELO, 4)
    assert t1_first_25 == pytest.approx(expected_reverted, abs=1e-4)


def test_rolling_window_game1_null_and_counterfactual_no_leakage() -> None:
    """Verify SQL ROWS BETWEEN N PRECEDING AND 1 PRECEDING enforces strict point-in-time."""
    query = """
    SELECT
        game_id,
        team_id,
        game_date,
        AVG(net_rating) OVER (
            PARTITION BY team_id
            ORDER BY game_date ASC, game_id ASC
            ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING
        ) AS net_rating_l5,
        AVG(three_pt_pct) OVER (
            PARTITION BY team_id
            ORDER BY game_date ASC, game_id ASC
            ROWS BETWEEN 10 PRECEDING AND 1 PRECEDING
        ) AS three_pt_pct_l10
    FROM team_games
    ORDER BY team_id, game_date, game_id
    """

    def _run_window(g2_net_rating: float, g2_three_pt: float) -> list[tuple]:
        conn = sqlite3.connect(":memory:")
        conn.execute(
            "CREATE TABLE team_games (game_id TEXT, team_id INT, game_date TEXT, net_rating REAL, three_pt_pct REAL)"
        )
        conn.executemany(
            "INSERT INTO team_games VALUES (?, ?, ?, ?, ?)",
            [
                ("G1", 1, "2024-10-22", 8.0, 0.36),
                ("G2", 1, "2024-10-24", g2_net_rating, g2_three_pt),
                ("G3", 1, "2024-10-26", 4.0, 0.34),
            ],
        )
        return conn.execute(query).fetchall()

    baseline = _run_window(g2_net_rating=12.0, g2_three_pt=0.45)
    perturbed = _run_window(g2_net_rating=-25.0, g2_three_pt=0.15)

    # Game 1 rolling features must be NULL
    assert baseline[0][3] is None
    assert baseline[0][4] is None

    # Features for G1 and G2 (<= 2024-10-24) must remain untouched when G2 outcome changes
    assert baseline[0] == perturbed[0]
    assert baseline[1] == perturbed[1]

    # Only G3 (> 2024-10-24) changes
    assert baseline[2][3] != perturbed[2][3]
