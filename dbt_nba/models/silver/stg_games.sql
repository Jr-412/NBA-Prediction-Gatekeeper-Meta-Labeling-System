{{ config(
    materialized='table',
    indexes=[
        {'columns': ['game_id', 'team_id'], 'unique': true},
        {'columns': ['team_id', 'game_date', 'game_id']}
    ]
) }}

WITH base AS (
    SELECT
        t.game_id,
        t.team_id,
        o.team_id AS opponent_team_id,
        t.season_id,
        t.season,
        UPPER(TRIM(t.team_abbreviation)) AS team_abbreviation,
        UPPER(TRIM(o.team_abbreviation)) AS opponent_abbreviation,
        TRIM(t.team_name) AS team_name,
        t.game_date,
        (t.matchup LIKE '% vs. %') AS is_home,
        (t.wl = 'W') AS is_win,
        t.min AS team_minutes,
        t.pts,
        o.pts AS opp_pts,
        (t.pts - o.pts) AS point_margin,
        t.fgm,
        t.fga,
        t.fg3m,
        t.fg3a,
        t.ftm,
        t.fta,
        t.oreb,
        t.dreb,
        t.reb,
        t.ast,
        t.stl,
        t.blk,
        t.tov,
        t.pf,
        o.tov AS opp_tov,
        o.stl AS opp_stl,
        o.fgm AS opp_fgm,
        o.fga AS opp_fga,
        o.fg3m AS opp_fg3m,
        o.fg3a AS opp_fg3a,
        o.fta AS opp_fta,
        0.5 * (
            (COALESCE(t.fga, 0) + 0.44 * COALESCE(t.fta, 0) - COALESCE(t.oreb, 0) + COALESCE(t.tov, 0))
            + (COALESCE(o.fga, 0) + 0.44 * COALESCE(o.fta, 0) - COALESCE(o.oreb, 0) + COALESCE(o.tov, 0))
        ) AS possessions
    FROM {{ source('bronze', 'games_raw') }} t
    INNER JOIN {{ source('bronze', 'games_raw') }} o
        ON t.game_id = o.game_id
        AND t.team_id <> o.team_id
)

SELECT
    game_id,
    team_id,
    opponent_team_id,
    season_id,
    season,
    team_abbreviation,
    opponent_abbreviation,
    team_name,
    game_date,
    is_home,
    is_win,
    team_minutes,
    pts,
    opp_pts,
    point_margin,
    fgm,
    fga,
    fg3m,
    fg3a,
    ftm,
    fta,
    oreb,
    dreb,
    reb,
    ast,
    stl,
    blk,
    tov,
    pf,
    possessions,
    100.0 * pts / NULLIF(possessions, 0.0) AS offensive_rating,
    100.0 * opp_pts / NULLIF(possessions, 0.0) AS defensive_rating,
    100.0 * (pts - opp_pts) / NULLIF(possessions, 0.0) AS net_rating,
    48.0 * possessions / NULLIF(team_minutes / 5.0, 0.0) AS pace,
    (fgm + 0.5 * fg3m) / NULLIF(fga::double precision, 0.0) AS efg_pct,
    fg3m / NULLIF(fg3a::double precision, 0.0) AS three_pt_pct,
    tov / NULLIF((fga + 0.44 * fta + tov)::double precision, 0.0) AS tov_pct,
    stl / NULLIF(possessions, 0.0) AS stl_rate,
    opp_tov / NULLIF((opp_fga + 0.44 * opp_fta + opp_tov)::double precision, 0.0) AS opp_tov_pct,
    (fgm - fg3m) / NULLIF((fga - fg3a)::double precision, 0.0) AS two_pt_pct,
    (opp_fgm - opp_fg3m) / NULLIF((opp_fga - opp_fg3a)::double precision, 0.0) AS opp_two_pt_pct_allowed
FROM base
