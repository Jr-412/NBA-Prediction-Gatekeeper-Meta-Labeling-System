{{ config(
    materialized='table',
    indexes=[
        {'columns': ['game_id'], 'unique': true},
        {'columns': ['season', 'game_date']},
        {'columns': ['is_scheduled', 'game_date']}
    ]
) }}

WITH paired AS (
    SELECT
        *,
        ROW_NUMBER() OVER (
            PARTITION BY game_id
            ORDER BY is_home DESC, team_id ASC
        ) AS side_rank
    FROM {{ ref('team_features_pit') }}
),

home_side AS (
    SELECT * FROM paired WHERE side_rank = 1
),

away_side AS (
    SELECT * FROM paired WHERE side_rank = 2
)

SELECT
    h.game_id,
    h.season,
    h.game_date,
    h.is_scheduled,
    h.is_home AS home_is_home,
    h.is_win AS home_win,

    h.team_id AS home_team_id,
    h.team_abbreviation AS home_team,
    a.team_id AS away_team_id,
    a.team_abbreviation AS away_team,

    -- Home point-in-time features
    h.elo_pre_game AS home_elo_pre_game,
    h.net_rating_l5 AS home_net_rating_l5,
    h.net_rating_l10 AS home_net_rating_l10,
    h.net_rating_l20 AS home_net_rating_l20,
    h.off_rating_l10 AS home_off_rating_l10,
    h.def_rating_l10 AS home_def_rating_l10,
    h.pace_l10 AS home_pace_l10,
    h.efg_pct_l10 AS home_efg_pct_l10,
    h.two_pt_pct_l10 AS home_two_pt_pct_l10,
    h.opp_two_pt_pct_allowed_l10 AS home_opp_two_pt_pct_allowed_l10,
    h.tov_pct_l10 AS home_tov_pct_l10,
    h.stl_rate_l10 AS home_stl_rate_l10,
    h.win_pct_season_to_date AS home_win_pct_std,
    h.days_rest AS home_days_rest,
    h.is_back_to_back AS home_is_back_to_back,
    h.games_in_last_4_days AS home_games_in_last_4_days,
    h.three_pt_overperformance AS home_three_pt_overperformance,
    h.margin_std_l10 AS home_margin_std_l10,
    h.missing_impact_score AS home_missing_impact_score,
    h.questionable_impact_score AS home_questionable_impact_score,

    -- Away point-in-time features
    a.elo_pre_game AS away_elo_pre_game,
    a.net_rating_l5 AS away_net_rating_l5,
    a.net_rating_l10 AS away_net_rating_l10,
    a.net_rating_l20 AS away_net_rating_l20,
    a.off_rating_l10 AS away_off_rating_l10,
    a.def_rating_l10 AS away_def_rating_l10,
    a.pace_l10 AS away_pace_l10,
    a.efg_pct_l10 AS away_efg_pct_l10,
    a.two_pt_pct_l10 AS away_two_pt_pct_l10,
    a.opp_two_pt_pct_allowed_l10 AS away_opp_two_pt_pct_allowed_l10,
    a.tov_pct_l10 AS away_tov_pct_l10,
    a.stl_rate_l10 AS away_stl_rate_l10,
    a.win_pct_season_to_date AS away_win_pct_std,
    a.days_rest AS away_days_rest,
    a.is_back_to_back AS away_is_back_to_back,
    a.games_in_last_4_days AS away_games_in_last_4_days,
    a.is_high_altitude_away AS away_is_high_altitude_away,
    a.three_pt_overperformance AS away_three_pt_overperformance,
    a.margin_std_l10 AS away_margin_std_l10,
    a.missing_impact_score AS away_missing_impact_score,
    a.questionable_impact_score AS away_questionable_impact_score,

    -- Matchup differences & mismatches
    (h.elo_pre_game - a.elo_pre_game) AS elo_diff,
    (h.net_rating_l5 - a.net_rating_l5) AS net_rating_l5_diff,
    (h.net_rating_l10 - a.net_rating_l10) AS net_rating_l10_diff,
    (h.net_rating_l20 - a.net_rating_l20) AS net_rating_l20_diff,
    (h.pace_l10 - a.pace_l10) AS pace_l10_diff,
    (h.efg_pct_l10 - a.efg_pct_l10) AS efg_pct_l10_diff,
    (h.win_pct_season_to_date - a.win_pct_season_to_date) AS win_pct_std_diff,
    (h.days_rest - a.days_rest) AS days_rest_diff,
    (h.missing_impact_score - a.missing_impact_score) AS missing_impact_diff,
    (h.two_pt_pct_l10 - a.opp_two_pt_pct_allowed_l10) AS home_paint_mismatch,
    (a.two_pt_pct_l10 - h.opp_two_pt_pct_allowed_l10) AS away_paint_mismatch,
    (h.tov_pct_l10 - a.stl_rate_l10) AS home_tov_vs_away_stl_mismatch,
    (a.tov_pct_l10 - h.stl_rate_l10) AS away_tov_vs_home_stl_mismatch,
    (a.tov_pct_l10 - h.tov_pct_l10) AS home_ball_security_edge
FROM home_side h
INNER JOIN away_side a
    ON h.game_id = a.game_id
