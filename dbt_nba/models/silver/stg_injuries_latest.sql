{{ config(materialized='table') }}

WITH ranked AS (
    SELECT
        report_date,
        fetched_at,
        source,
        UPPER(TRIM(team_abbreviation)) AS team_abbreviation,
        TRIM(player_name) AS player_name,
        LOWER(REGEXP_REPLACE(TRIM(player_name), '[^a-zA-Z0-9\s]', '', 'g')) AS player_name_norm,
        status,
        detail,
        ROW_NUMBER() OVER (
            PARTITION BY report_date, UPPER(TRIM(team_abbreviation)), LOWER(TRIM(player_name))
            ORDER BY fetched_at DESC
        ) AS rn
    FROM {{ source('bronze', 'injuries_raw') }}
)

SELECT
    report_date,
    fetched_at,
    source,
    team_abbreviation,
    player_name,
    player_name_norm,
    status,
    detail
FROM ranked
WHERE rn = 1
