{{ config(
    materialized='table',
    indexes=[
        {'columns': ['game_id', 'player_id'], 'unique': true},
        {'columns': ['team_id', 'game_date', 'game_id']},
        {'columns': ['game_id', 'team_id', 'player_id']}
    ]
) }}

SELECT
    game_id,
    player_id,
    TRIM(player_name) AS player_name,
    LOWER(REGEXP_REPLACE(TRIM(player_name), '[^a-zA-Z0-9\s]', '', 'g')) AS player_name_norm,
    team_id,
    UPPER(TRIM(team_abbreviation)) AS team_abbreviation,
    season,
    game_date,
    GREATEST(COALESCE(min, 0.0), 0.0) AS minutes_played,
    COALESCE(pts, 0) AS pts,
    COALESCE(reb, 0) AS reb,
    COALESCE(ast, 0) AS ast,
    COALESCE(stl, 0) AS stl,
    COALESCE(blk, 0) AS blk,
    COALESCE(tov, 0) AS tov,
    COALESCE(plus_minus, 0.0) AS plus_minus,
    GREATEST(
        0.0,
        (
            COALESCE(pts, 0)
            + 0.7 * COALESCE(ast, 0)
            + 0.7 * COALESCE(reb, 0)
            + COALESCE(stl, 0)
            + COALESCE(blk, 0)
            - 0.7 * GREATEST(COALESCE(fga, 0) - COALESCE(fgm, 0), 0)
            - COALESCE(tov, 0)
            + 0.3 * COALESCE(plus_minus, 0.0)
        ) / 10.0
    ) AS net_impact
FROM {{ source('bronze', 'player_boxscores_raw') }}
WHERE COALESCE(min, 0.0) > 0.0
