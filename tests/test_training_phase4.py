"""Unit tests for Model 1 walk-forward splitting and pick-vs-opponent orientation."""

from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest

from src.features.pick_perspective import (
    META_FEATURE_COLUMNS,
    orient_dataframe_to_picks,
    orient_matchup_to_pick,
)
from src.training.train_model1 import run_walk_forward, select_completed_seasons


def _sample_matchup(home_win: bool | None = True) -> dict:
    return {
        "game_id": "0022500100",
        "season": "2025-26",
        "game_date": date(2025, 11, 10),
        "is_scheduled": False,
        "home_is_home": True,
        "home_win": home_win,
        "home_team_id": 10,
        "home_team": "DEN",
        "away_team_id": 20,
        "away_team": "LAL",
        "home_elo_pre_game": 1580.0,
        "away_elo_pre_game": 1520.0,
        "home_net_rating_l5": 6.0,
        "away_net_rating_l5": 1.0,
        "home_net_rating_l10": 5.0,
        "away_net_rating_l10": 2.0,
        "home_net_rating_l20": 4.0,
        "away_net_rating_l20": 1.5,
        "home_pace_l10": 99.0,
        "away_pace_l10": 101.0,
        "home_efg_pct_l10": 0.55,
        "away_efg_pct_l10": 0.52,
        "home_win_pct_std": 0.70,
        "away_win_pct_std": 0.55,
        "home_days_rest": 2,
        "away_days_rest": 1,
        "home_is_back_to_back": False,
        "away_is_back_to_back": True,
        "home_games_in_last_4_days": 1,
        "away_games_in_last_4_days": 3,
        "away_is_high_altitude_away": True,
        "home_three_pt_overperformance": 0.03,
        "away_three_pt_overperformance": -0.02,
        "home_margin_std_l10": 8.5,
        "away_margin_std_l10": 12.0,
        "home_missing_impact_score": 0.5,
        "away_missing_impact_score": 2.5,
        "home_questionable_impact_score": 0.0,
        "away_questionable_impact_score": 1.1,
        "home_paint_mismatch": 0.04,
        "away_paint_mismatch": -0.01,
        "home_tov_vs_away_stl_mismatch": 0.05,
        "away_tov_vs_home_stl_mismatch": 0.09,
        "home_ball_security_edge": 0.02,
    }


def test_orient_matchup_to_pick_symmetry_and_labels() -> None:
    m = _sample_matchup(home_win=True)

    pick_home = orient_matchup_to_pick(m, picked_team="DEN", prob_home_win=0.68)
    pick_away = orient_matchup_to_pick(m, picked_team="LAL", prob_home_win=0.68)

    assert pick_home["is_model1_favorite"] is True
    assert pick_home["y_meta"] == 0
    assert pick_home["pick_is_home"] == 1
    assert pick_home["pick_elo_diff"] == pytest.approx(60.0)
    assert pick_home["pick_is_high_altitude_away"] == 0
    assert pick_home["opp_is_high_altitude_away"] == 1
    assert pick_home["pick_ball_security_edge"] == pytest.approx(0.02)

    assert pick_away["is_model1_favorite"] is False
    assert pick_away["y_meta"] == 1
    assert pick_away["pick_is_home"] == 0
    assert pick_away["model1_prob_for_pick"] == pytest.approx(0.32)
    assert pick_away["pick_elo_diff"] == pytest.approx(-60.0)
    assert pick_away["pick_is_high_altitude_away"] == 1
    assert pick_away["opp_is_high_altitude_away"] == 0
    assert pick_away["pick_ball_security_edge"] == pytest.approx(-0.02)

    for col in META_FEATURE_COLUMNS:
        assert col in pick_home
        assert col in pick_away

    with pytest.raises(ValueError, match="not playing"):
        orient_matchup_to_pick(m, picked_team="BOS", prob_home_win=0.5)


def test_orient_dataframe_to_picks_no_outcome_columns() -> None:
    m = _sample_matchup(home_win=False)
    m["prob_home_win"] = 0.62
    df = pl.DataFrame([m])

    meta_df = orient_dataframe_to_picks(df, include_underdog=True)
    assert meta_df.height == 2
    assert "home_win" not in meta_df.columns
    assert sorted(meta_df["y_meta"].to_list()) == [0, 1]


def test_walk_forward_strict_temporal_folds() -> None:
    rng = np.random.default_rng(7)
    seasons = ["2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]
    rows = []
    start = date(2021, 10, 20)
    idx = 0
    for s_idx, season in enumerate(seasons):
        for g in range(850):
            elo_diff = float(rng.normal(0, 120))
            is_home = bool(g % 2 == 0)
            nr_diff = float(rng.normal(0, 6))
            rest_diff = float(rng.integers(-2, 3))
            logit = 0.008 * elo_diff + (0.3 if is_home else 0.0) + 0.05 * nr_diff
            prob = 1.0 / (1.0 + np.exp(-logit))
            home_win = bool(rng.random() < prob)
            rows.append(
                {
                    "game_id": f"G{idx:05d}",
                    "season": season,
                    "game_date": start + timedelta(days=s_idx * 365 + (g // 5)),
                    "home_win": home_win,
                    "elo_diff": elo_diff,
                    "home_is_home": is_home,
                    "net_rating_l10_diff": nr_diff,
                    "days_rest_diff": rest_diff,
                }
            )
            idx += 1

    df = pl.DataFrame(rows)
    selected = select_completed_seasons(df, max_seasons=5)
    assert selected == seasons

    oof_df, metrics = run_walk_forward(df, selected)
    assert len(metrics) == 3
    assert oof_df["season"].unique().sort().to_list() == ["2023-24", "2024-25", "2025-26"]
    assert oof_df.height == 3 * 850
    assert all(m.accuracy > m.home_baseline_accuracy for m in metrics)
    assert all(m.brier_score < m.home_baseline_brier for m in metrics)
