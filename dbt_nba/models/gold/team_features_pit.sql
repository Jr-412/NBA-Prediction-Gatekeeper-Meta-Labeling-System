{{ config(
    materialized='table',
    indexes=[
        {'columns': ['game_id', 'team_id'], 'unique': true},
        {'columns': ['team_id', 'game_date']},
        {'columns': ['game_date']}
    ]
) }}

WITH latest_schedule_date AS (
    SELECT MAX(game_date) AS max_date
    FROM {{ source('bronze', 'schedule_today') }}
),

scheduled_team_games AS (
    SELECT
        s.game_id,
        s.home_team_id AS team_id,
        s.away_team_id AS opponent_team_id,
        CASE
            WHEN EXTRACT(MONTH FROM s.game_date) >= 9
                THEN EXTRACT(YEAR FROM s.game_date)::text || '-' || RIGHT((EXTRACT(YEAR FROM s.game_date)::int + 1)::text, 2)
            ELSE (EXTRACT(YEAR FROM s.game_date)::int - 1)::text || '-' || RIGHT(EXTRACT(YEAR FROM s.game_date)::int::text, 2)
        END AS season,
        s.home_team_tricode AS team_abbreviation,
        s.away_team_tricode AS opponent_abbreviation,
        s.game_date,
        TRUE AS is_home,
        NULL::boolean AS is_win,
        NULL::double precision AS point_margin,
        NULL::double precision AS offensive_rating,
        NULL::double precision AS defensive_rating,
        NULL::double precision AS net_rating,
        NULL::double precision AS pace,
        NULL::double precision AS efg_pct,
        NULL::double precision AS three_pt_pct,
        NULL::double precision AS tov_pct,
        NULL::double precision AS stl_rate,
        NULL::double precision AS opp_tov_pct,
        NULL::double precision AS two_pt_pct,
        NULL::double precision AS opp_two_pt_pct_allowed,
        TRUE AS is_scheduled
    FROM {{ source('bronze', 'schedule_today') }} s
    CROSS JOIN latest_schedule_date lsd
    WHERE s.game_date = lsd.max_date
      AND NOT EXISTS (
          SELECT 1
          FROM {{ ref('stg_games') }} g
          WHERE g.game_id = s.game_id
            AND g.team_id = s.home_team_id
      )

    UNION ALL

    SELECT
        s.game_id,
        s.away_team_id AS team_id,
        s.home_team_id AS opponent_team_id,
        CASE
            WHEN EXTRACT(MONTH FROM s.game_date) >= 9
                THEN EXTRACT(YEAR FROM s.game_date)::text || '-' || RIGHT((EXTRACT(YEAR FROM s.game_date)::int + 1)::text, 2)
            ELSE (EXTRACT(YEAR FROM s.game_date)::int - 1)::text || '-' || RIGHT(EXTRACT(YEAR FROM s.game_date)::int::text, 2)
        END AS season,
        s.away_team_tricode AS team_abbreviation,
        s.home_team_tricode AS opponent_abbreviation,
        s.game_date,
        FALSE AS is_home,
        NULL::boolean AS is_win,
        NULL::double precision AS point_margin,
        NULL::double precision AS offensive_rating,
        NULL::double precision AS defensive_rating,
        NULL::double precision AS net_rating,
        NULL::double precision AS pace,
        NULL::double precision AS efg_pct,
        NULL::double precision AS three_pt_pct,
        NULL::double precision AS tov_pct,
        NULL::double precision AS stl_rate,
        NULL::double precision AS opp_tov_pct,
        NULL::double precision AS two_pt_pct,
        NULL::double precision AS opp_two_pt_pct_allowed,
        TRUE AS is_scheduled
    FROM {{ source('bronze', 'schedule_today') }} s
    CROSS JOIN latest_schedule_date lsd
    WHERE s.game_date = lsd.max_date
      AND NOT EXISTS (
          SELECT 1
          FROM {{ ref('stg_games') }} g
          WHERE g.game_id = s.game_id
            AND g.team_id = s.away_team_id
      )
),

all_team_games AS (
    SELECT
        game_id,
        team_id,
        opponent_team_id,
        season,
        team_abbreviation,
        opponent_abbreviation,
        game_date,
        is_home,
        is_win,
        point_margin::double precision AS point_margin,
        offensive_rating,
        defensive_rating,
        net_rating,
        pace,
        efg_pct,
        three_pt_pct,
        tov_pct,
        stl_rate,
        opp_tov_pct,
        two_pt_pct,
        opp_two_pt_pct_allowed,
        FALSE AS is_scheduled
    FROM {{ ref('stg_games') }}

    UNION ALL

    SELECT * FROM scheduled_team_games
),

team_timeline AS (
    SELECT
        g.*,
        (g.game_date - DATE '2000-01-01')::integer AS date_int,
        ROW_NUMBER() OVER (
            PARTITION BY g.team_id
            ORDER BY g.game_date ASC, g.is_scheduled ASC, g.game_id ASC
        ) AS team_game_seq
    FROM all_team_games g
),

latest_team_elo AS (
    SELECT DISTINCT ON (team_id)
        team_id,
        season AS last_elo_season,
        elo_post_game AS last_elo_post_game
    FROM {{ source('silver_external', 'team_elo_history') }}
    ORDER BY team_id, game_date DESC, game_id DESC
),

rolling_windows AS (
    SELECT
        t.*,
        COALESCE(
            e.elo_pre_game,
            CASE
                WHEN lte.last_elo_post_game IS NULL THEN 1500.0
                WHEN lte.last_elo_season <> t.season THEN 0.75 * lte.last_elo_post_game + 0.25 * 1500.0
                ELSE lte.last_elo_post_game
            END
        ) AS elo_pre_game,

        -- Base rolling strength (strictly prior completed games)
        AVG(t.net_rating) FILTER (WHERE NOT t.is_scheduled) OVER (
            PARTITION BY t.team_id
            ORDER BY t.game_date ASC, t.is_scheduled ASC, t.game_id ASC
            ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING
        ) AS net_rating_l5,
        AVG(t.net_rating) FILTER (WHERE NOT t.is_scheduled) OVER (
            PARTITION BY t.team_id
            ORDER BY t.game_date ASC, t.is_scheduled ASC, t.game_id ASC
            ROWS BETWEEN 10 PRECEDING AND 1 PRECEDING
        ) AS net_rating_l10,
        AVG(t.net_rating) FILTER (WHERE NOT t.is_scheduled) OVER (
            PARTITION BY t.team_id
            ORDER BY t.game_date ASC, t.is_scheduled ASC, t.game_id ASC
            ROWS BETWEEN 20 PRECEDING AND 1 PRECEDING
        ) AS net_rating_l20,
        AVG(t.offensive_rating) FILTER (WHERE NOT t.is_scheduled) OVER (
            PARTITION BY t.team_id
            ORDER BY t.game_date ASC, t.is_scheduled ASC, t.game_id ASC
            ROWS BETWEEN 10 PRECEDING AND 1 PRECEDING
        ) AS off_rating_l10,
        AVG(t.defensive_rating) FILTER (WHERE NOT t.is_scheduled) OVER (
            PARTITION BY t.team_id
            ORDER BY t.game_date ASC, t.is_scheduled ASC, t.game_id ASC
            ROWS BETWEEN 10 PRECEDING AND 1 PRECEDING
        ) AS def_rating_l10,
        AVG(t.pace) FILTER (WHERE NOT t.is_scheduled) OVER (
            PARTITION BY t.team_id
            ORDER BY t.game_date ASC, t.is_scheduled ASC, t.game_id ASC
            ROWS BETWEEN 10 PRECEDING AND 1 PRECEDING
        ) AS pace_l10,
        AVG(t.efg_pct) FILTER (WHERE NOT t.is_scheduled) OVER (
            PARTITION BY t.team_id
            ORDER BY t.game_date ASC, t.is_scheduled ASC, t.game_id ASC
            ROWS BETWEEN 10 PRECEDING AND 1 PRECEDING
        ) AS efg_pct_l10,
        AVG(t.two_pt_pct) FILTER (WHERE NOT t.is_scheduled) OVER (
            PARTITION BY t.team_id
            ORDER BY t.game_date ASC, t.is_scheduled ASC, t.game_id ASC
            ROWS BETWEEN 10 PRECEDING AND 1 PRECEDING
        ) AS two_pt_pct_l10,
        AVG(t.opp_two_pt_pct_allowed) FILTER (WHERE NOT t.is_scheduled) OVER (
            PARTITION BY t.team_id
            ORDER BY t.game_date ASC, t.is_scheduled ASC, t.game_id ASC
            ROWS BETWEEN 10 PRECEDING AND 1 PRECEDING
        ) AS opp_two_pt_pct_allowed_l10,
        AVG(t.tov_pct) FILTER (WHERE NOT t.is_scheduled) OVER (
            PARTITION BY t.team_id
            ORDER BY t.game_date ASC, t.is_scheduled ASC, t.game_id ASC
            ROWS BETWEEN 10 PRECEDING AND 1 PRECEDING
        ) AS tov_pct_l10,
        AVG(t.stl_rate) FILTER (WHERE NOT t.is_scheduled) OVER (
            PARTITION BY t.team_id
            ORDER BY t.game_date ASC, t.is_scheduled ASC, t.game_id ASC
            ROWS BETWEEN 10 PRECEDING AND 1 PRECEDING
        ) AS stl_rate_l10,
        AVG(t.opp_tov_pct) FILTER (WHERE NOT t.is_scheduled) OVER (
            PARTITION BY t.team_id
            ORDER BY t.game_date ASC, t.is_scheduled ASC, t.game_id ASC
            ROWS BETWEEN 10 PRECEDING AND 1 PRECEDING
        ) AS opp_tov_pct_l10,
        AVG(CASE WHEN NOT t.is_scheduled AND t.is_win THEN 1.0 WHEN NOT t.is_scheduled THEN 0.0 END) OVER (
            PARTITION BY t.team_id, t.season
            ORDER BY t.game_date ASC, t.is_scheduled ASC, t.game_id ASC
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS win_pct_season_to_date,

        -- Fatigue
        (t.game_date - LAG(t.game_date) OVER (
            PARTITION BY t.team_id
            ORDER BY t.game_date ASC, t.is_scheduled ASC, t.game_id ASC
        ))::integer AS days_rest,
        COUNT(*) FILTER (WHERE NOT t.is_scheduled) OVER (
            PARTITION BY t.team_id
            ORDER BY t.date_int ASC
            RANGE BETWEEN 4 PRECEDING AND 1 PRECEDING
        )::integer AS games_in_last_4_days,
        ((NOT t.is_home) AND (t.opponent_abbreviation IN ('DEN', 'UTA'))) AS is_high_altitude_away,

        -- Instability & 3P regression
        AVG(t.three_pt_pct) FILTER (WHERE NOT t.is_scheduled) OVER (
            PARTITION BY t.team_id
            ORDER BY t.game_date ASC, t.is_scheduled ASC, t.game_id ASC
            ROWS BETWEEN 5 PRECEDING AND 1 PRECEDING
        ) AS three_pt_pct_l5,
        AVG(t.three_pt_pct) FILTER (WHERE NOT t.is_scheduled) OVER (
            PARTITION BY t.team_id, t.season
            ORDER BY t.game_date ASC, t.is_scheduled ASC, t.game_id ASC
            ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
        ) AS three_pt_pct_season,
        STDDEV_SAMP(t.point_margin) FILTER (WHERE NOT t.is_scheduled) OVER (
            PARTITION BY t.team_id
            ORDER BY t.game_date ASC, t.is_scheduled ASC, t.game_id ASC
            ROWS BETWEEN 10 PRECEDING AND 1 PRECEDING
        ) AS margin_std_l10
    FROM team_timeline t
    LEFT JOIN {{ source('silver_external', 'team_elo_history') }} e
        ON t.game_id = e.game_id
        AND t.team_id = e.team_id
    LEFT JOIN latest_team_elo lte
        ON t.team_id = lte.team_id
),

prior_rotation_regulars AS (
    SELECT
        g.game_id,
        g.team_id,
        g.team_abbreviation,
        g.game_date,
        g.is_scheduled,
        pg.player_id,
        MAX(pg.player_name_norm) AS player_name_norm,
        AVG(pg.net_impact) AS avg_net_impact
    FROM team_timeline g
    INNER JOIN team_timeline g_prev
        ON g.team_id = g_prev.team_id
        AND NOT g_prev.is_scheduled
        AND g_prev.team_game_seq BETWEEN GREATEST(g.team_game_seq - 10, 1) AND (g.team_game_seq - 1)
    INNER JOIN {{ ref('stg_player_games') }} pg
        ON pg.game_id = g_prev.game_id
        AND pg.team_id = g_prev.team_id
    GROUP BY
        g.game_id,
        g.team_id,
        g.team_abbreviation,
        g.game_date,
        g.is_scheduled,
        pg.player_id
    HAVING COUNT(*) >= 3
       AND AVG(pg.minutes_played) >= 12.0
),

latest_injury_date AS (
    SELECT MAX(report_date) AS max_report_date
    FROM {{ ref('stg_injuries_latest') }}
),

active_injuries AS (
    SELECT
        inj.team_abbreviation,
        inj.player_name_norm,
        inj.status
    FROM {{ ref('stg_injuries_latest') }} inj
    CROSS JOIN latest_injury_date lid
    WHERE inj.report_date = lid.max_report_date
),

absence_scores AS (
    SELECT
        r.game_id,
        r.team_id,
        COALESCE(
            SUM(
                CASE
                    WHEN NOT r.is_scheduled AND played.player_id IS NULL THEN r.avg_net_impact
                    WHEN r.is_scheduled AND inj.status IN ('Out', 'Doubtful') THEN r.avg_net_impact
                    ELSE 0.0
                END
            ),
            0.0
        ) AS missing_impact_score,
        COALESCE(
            SUM(
                CASE
                    WHEN r.is_scheduled AND inj.status IN ('Questionable', 'Day-To-Day') THEN r.avg_net_impact
                    ELSE 0.0
                END
            ),
            0.0
        ) AS questionable_impact_score
    FROM prior_rotation_regulars r
    LEFT JOIN {{ ref('stg_player_games') }} played
        ON NOT r.is_scheduled
        AND played.game_id = r.game_id
        AND played.team_id = r.team_id
        AND played.player_id = r.player_id
    LEFT JOIN active_injuries inj
        ON r.is_scheduled
        AND inj.team_abbreviation = r.team_abbreviation
        AND inj.player_name_norm = r.player_name_norm
    GROUP BY r.game_id, r.team_id
)

SELECT
    rw.game_id,
    rw.team_id,
    rw.opponent_team_id,
    rw.season,
    rw.team_abbreviation,
    rw.opponent_abbreviation,
    rw.game_date,
    rw.team_game_seq,
    rw.is_home,
    rw.is_win,
    rw.is_scheduled,
    rw.elo_pre_game,
    rw.net_rating_l5,
    rw.net_rating_l10,
    rw.net_rating_l20,
    rw.off_rating_l10,
    rw.def_rating_l10,
    rw.pace_l10,
    rw.efg_pct_l10,
    rw.two_pt_pct_l10,
    rw.opp_two_pt_pct_allowed_l10,
    rw.tov_pct_l10,
    rw.stl_rate_l10,
    rw.opp_tov_pct_l10,
    rw.win_pct_season_to_date,
    rw.days_rest,
    COALESCE(rw.days_rest <= 1, FALSE) AS is_back_to_back,
    rw.games_in_last_4_days,
    rw.is_high_altitude_away,
    rw.three_pt_pct_l5,
    rw.three_pt_pct_season,
    (rw.three_pt_pct_l5 - rw.three_pt_pct_season) AS three_pt_overperformance,
    rw.margin_std_l10,
    COALESCE(ab.missing_impact_score, 0.0) AS missing_impact_score,
    COALESCE(ab.questionable_impact_score, 0.0) AS questionable_impact_score
FROM rolling_windows rw
LEFT JOIN absence_scores ab
    ON rw.game_id = ab.game_id
    AND rw.team_id = ab.team_id
