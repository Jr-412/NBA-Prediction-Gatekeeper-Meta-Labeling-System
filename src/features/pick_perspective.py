"""Shared helper to re-orient game matchup features into pick vs opponent perspective."""

from typing import Any

import polars as pl

MODEL1_FEATURES: list[str] = [
    "elo_diff",
    "home_is_home",
    "net_rating_l10_diff",
    "days_rest_diff",
]

META_FEATURE_COLUMNS: list[str] = [
    "model1_prob_for_pick",
    "model1_confidence",
    "pick_is_home",
    "pick_elo_pre_game",
    "opp_elo_pre_game",
    "pick_elo_diff",
    "pick_net_rating_l5",
    "opp_net_rating_l5",
    "pick_net_rating_l5_diff",
    "pick_net_rating_l10",
    "opp_net_rating_l10",
    "pick_net_rating_l10_diff",
    "pick_net_rating_l20",
    "opp_net_rating_l20",
    "pick_net_rating_l20_diff",
    "pick_pace_l10",
    "opp_pace_l10",
    "pick_pace_diff",
    "pick_efg_pct_l10",
    "opp_efg_pct_l10",
    "pick_efg_pct_diff",
    "pick_win_pct_std",
    "opp_win_pct_std",
    "pick_win_pct_std_diff",
    "pick_days_rest",
    "opp_days_rest",
    "pick_days_rest_diff",
    "pick_is_back_to_back",
    "opp_is_back_to_back",
    "pick_games_in_last_4_days",
    "opp_games_in_last_4_days",
    "pick_is_high_altitude_away",
    "opp_is_high_altitude_away",
    "pick_3p_overperformance",
    "opp_3p_overperformance",
    "pick_margin_std_l10",
    "opp_margin_std_l10",
    "pick_missing_impact",
    "opp_missing_impact",
    "pick_missing_impact_diff",
    "pick_questionable_impact",
    "opp_questionable_impact",
    "pick_paint_mismatch",
    "opp_paint_mismatch",
    "pick_tov_vs_opp_stl_mismatch",
    "opp_tov_vs_pick_stl_mismatch",
    "pick_ball_security_edge",
]


def _opt_float(val: Any) -> float | None:
    return None if val is None else float(val)


def _diff(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return a - b


def orient_matchup_to_pick(
    matchup: dict[str, Any],
    picked_team: str,
    prob_home_win: float,
) -> dict[str, Any]:
    """Convert a `gold.matchup_features` row into `pick` vs `opponent` feature orientation."""
    pick_code = picked_team.strip().upper()
    home_team = str(matchup["home_team"]).strip().upper()
    away_team = str(matchup["away_team"]).strip().upper()

    if pick_code == home_team:
        pick_prefix, opp_prefix = "home", "away"
        pick_is_home = 1 if matchup.get("home_is_home") else 0
        prob_pick = float(prob_home_win)
        pick_high_alt = 0
        opp_high_alt = 1 if matchup.get("away_is_high_altitude_away") else 0
        pick_paint = _opt_float(matchup.get("home_paint_mismatch"))
        opp_paint = _opt_float(matchup.get("away_paint_mismatch"))
        pick_tov_stl = _opt_float(matchup.get("home_tov_vs_away_stl_mismatch"))
        opp_tov_stl = _opt_float(matchup.get("away_tov_vs_home_stl_mismatch"))
        ball_edge = _opt_float(matchup.get("home_ball_security_edge"))
    elif pick_code == away_team:
        pick_prefix, opp_prefix = "away", "home"
        pick_is_home = 0
        prob_pick = 1.0 - float(prob_home_win)
        pick_high_alt = 1 if matchup.get("away_is_high_altitude_away") else 0
        opp_high_alt = 0
        pick_paint = _opt_float(matchup.get("away_paint_mismatch"))
        opp_paint = _opt_float(matchup.get("home_paint_mismatch"))
        pick_tov_stl = _opt_float(matchup.get("away_tov_vs_home_stl_mismatch"))
        opp_tov_stl = _opt_float(matchup.get("home_tov_vs_away_stl_mismatch"))
        raw_edge = _opt_float(matchup.get("home_ball_security_edge"))
        ball_edge = None if raw_edge is None else -raw_edge
    else:
        raise ValueError(
            f"Picked team {pick_code!r} is not playing in game {matchup.get('game_id')} "
            f"({away_team} @ {home_team})."
        )

    pick_elo = float(matchup[f"{pick_prefix}_elo_pre_game"])
    opp_elo = float(matchup[f"{opp_prefix}_elo_pre_game"])
    pick_nr5 = _opt_float(matchup[f"{pick_prefix}_net_rating_l5"])
    opp_nr5 = _opt_float(matchup[f"{opp_prefix}_net_rating_l5"])
    pick_nr10 = _opt_float(matchup[f"{pick_prefix}_net_rating_l10"])
    opp_nr10 = _opt_float(matchup[f"{opp_prefix}_net_rating_l10"])
    pick_nr20 = _opt_float(matchup[f"{pick_prefix}_net_rating_l20"])
    opp_nr20 = _opt_float(matchup[f"{opp_prefix}_net_rating_l20"])
    pick_pace = _opt_float(matchup[f"{pick_prefix}_pace_l10"])
    opp_pace = _opt_float(matchup[f"{opp_prefix}_pace_l10"])
    pick_efg = _opt_float(matchup[f"{pick_prefix}_efg_pct_l10"])
    opp_efg = _opt_float(matchup[f"{opp_prefix}_efg_pct_l10"])
    pick_wp = _opt_float(matchup[f"{pick_prefix}_win_pct_std"])
    opp_wp = _opt_float(matchup[f"{opp_prefix}_win_pct_std"])
    pick_rest = _opt_float(matchup[f"{pick_prefix}_days_rest"])
    opp_rest = _opt_float(matchup[f"{opp_prefix}_days_rest"])
    pick_miss = float(matchup[f"{pick_prefix}_missing_impact_score"] or 0.0)
    opp_miss = float(matchup[f"{opp_prefix}_missing_impact_score"] or 0.0)
    pick_quest = float(matchup[f"{pick_prefix}_questionable_impact_score"] or 0.0)
    opp_quest = float(matchup[f"{opp_prefix}_questionable_impact_score"] or 0.0)

    is_favorite = (pick_code == home_team and prob_home_win >= 0.5) or (
        pick_code == away_team and prob_home_win < 0.5
    )

    home_win = matchup.get("home_win")
    y_meta: int | None = None
    if home_win is not None:
        pick_won = bool(home_win) if pick_code == home_team else (not bool(home_win))
        y_meta = 0 if pick_won else 1

    return {
        "game_id": str(matchup["game_id"]),
        "season": str(matchup["season"]),
        "game_date": matchup["game_date"],
        "picked_team_id": int(matchup[f"{pick_prefix}_team_id"]),
        "picked_team": pick_code,
        "opponent_team_id": int(matchup[f"{opp_prefix}_team_id"]),
        "opponent_team": str(matchup[f"{opp_prefix}_team"]).strip().upper(),
        "is_model1_favorite": bool(is_favorite),
        "y_meta": y_meta,
        "model1_prob_for_pick": prob_pick,
        "model1_confidence": abs(prob_pick - 0.5),
        "pick_is_home": pick_is_home,
        "pick_elo_pre_game": pick_elo,
        "opp_elo_pre_game": opp_elo,
        "pick_elo_diff": pick_elo - opp_elo,
        "pick_net_rating_l5": pick_nr5,
        "opp_net_rating_l5": opp_nr5,
        "pick_net_rating_l5_diff": _diff(pick_nr5, opp_nr5),
        "pick_net_rating_l10": pick_nr10,
        "opp_net_rating_l10": opp_nr10,
        "pick_net_rating_l10_diff": _diff(pick_nr10, opp_nr10),
        "pick_net_rating_l20": pick_nr20,
        "opp_net_rating_l20": opp_nr20,
        "pick_net_rating_l20_diff": _diff(pick_nr20, opp_nr20),
        "pick_pace_l10": pick_pace,
        "opp_pace_l10": opp_pace,
        "pick_pace_diff": _diff(pick_pace, opp_pace),
        "pick_efg_pct_l10": pick_efg,
        "opp_efg_pct_l10": opp_efg,
        "pick_efg_pct_diff": _diff(pick_efg, opp_efg),
        "pick_win_pct_std": pick_wp,
        "opp_win_pct_std": opp_wp,
        "pick_win_pct_std_diff": _diff(pick_wp, opp_wp),
        "pick_days_rest": pick_rest,
        "opp_days_rest": opp_rest,
        "pick_days_rest_diff": _diff(pick_rest, opp_rest),
        "pick_is_back_to_back": 1 if matchup[f"{pick_prefix}_is_back_to_back"] else 0,
        "opp_is_back_to_back": 1 if matchup[f"{opp_prefix}_is_back_to_back"] else 0,
        "pick_games_in_last_4_days": int(matchup[f"{pick_prefix}_games_in_last_4_days"] or 0),
        "opp_games_in_last_4_days": int(matchup[f"{opp_prefix}_games_in_last_4_days"] or 0),
        "pick_is_high_altitude_away": pick_high_alt,
        "opp_is_high_altitude_away": opp_high_alt,
        "pick_3p_overperformance": _opt_float(matchup[f"{pick_prefix}_three_pt_overperformance"]),
        "opp_3p_overperformance": _opt_float(matchup[f"{opp_prefix}_three_pt_overperformance"]),
        "pick_margin_std_l10": _opt_float(matchup[f"{pick_prefix}_margin_std_l10"]),
        "opp_margin_std_l10": _opt_float(matchup[f"{opp_prefix}_margin_std_l10"]),
        "pick_missing_impact": pick_miss,
        "opp_missing_impact": opp_miss,
        "pick_missing_impact_diff": pick_miss - opp_miss,
        "pick_questionable_impact": pick_quest,
        "opp_questionable_impact": opp_quest,
        "pick_paint_mismatch": pick_paint,
        "opp_paint_mismatch": opp_paint,
        "pick_tov_vs_opp_stl_mismatch": pick_tov_stl,
        "opp_tov_vs_pick_stl_mismatch": opp_tov_stl,
        "pick_ball_security_edge": ball_edge,
    }


def orient_dataframe_to_picks(
    matchups_df: pl.DataFrame,
    prob_home_col: str = "prob_home_win",
    include_underdog: bool = True,
) -> pl.DataFrame:
    """Transform a matchups DataFrame with Model 1 probabilities into pick-vs-opponent rows."""
    rows: list[dict[str, Any]] = []
    for matchup in matchups_df.iter_rows(named=True):
        prob_home = float(matchup[prob_home_col])
        fav_team = str(matchup["home_team"]) if prob_home >= 0.5 else str(matchup["away_team"])
        dog_team = str(matchup["away_team"]) if prob_home >= 0.5 else str(matchup["home_team"])

        rows.append(orient_matchup_to_pick(matchup, picked_team=fav_team, prob_home_win=prob_home))
        if include_underdog:
            rows.append(
                orient_matchup_to_pick(matchup, picked_team=dog_team, prob_home_win=prob_home)
            )
    return pl.DataFrame(rows)
