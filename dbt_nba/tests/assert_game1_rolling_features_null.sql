-- Game 1 for every team must have NULL rolling stats and baseline Elo prior = 1500.0
SELECT
    game_id,
    team_id,
    game_date
FROM {{ ref('team_features_pit') }}
WHERE team_game_seq = 1
  AND (
      net_rating_l5 IS NOT NULL
      OR net_rating_l10 IS NOT NULL
      OR net_rating_l20 IS NOT NULL
      OR pace_l10 IS NOT NULL
      OR efg_pct_l10 IS NOT NULL
      OR days_rest IS NOT NULL
      OR margin_std_l10 IS NOT NULL
      OR elo_pre_game <> 1500.0
  )
