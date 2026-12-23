-- Validate feature bounds across all rows in gold.team_features_pit
SELECT
    game_id,
    team_id
FROM {{ ref('team_features_pit') }}
WHERE elo_pre_game < 900.0
   OR elo_pre_game > 2300.0
   OR (efg_pct_l10 IS NOT NULL AND (efg_pct_l10 < 0.2 OR efg_pct_l10 > 0.9))
   OR (win_pct_season_to_date IS NOT NULL AND (win_pct_season_to_date < 0.0 OR win_pct_season_to_date > 1.0))
   OR games_in_last_4_days < 0
   OR games_in_last_4_days > 4
   OR missing_impact_score < 0.0
   OR questionable_impact_score < 0.0
