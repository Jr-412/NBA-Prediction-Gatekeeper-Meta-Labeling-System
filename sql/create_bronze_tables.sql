-- Bronze Layer Tables (Idempotent DDL)

CREATE TABLE IF NOT EXISTS bronze.games_raw (
    game_id VARCHAR(16) NOT NULL,
    team_id BIGINT NOT NULL,
    season_id VARCHAR(10) NOT NULL,
    season VARCHAR(10) NOT NULL,
    team_abbreviation VARCHAR(10) NOT NULL,
    team_name VARCHAR(64) NOT NULL,
    game_date DATE NOT NULL,
    matchup VARCHAR(32) NOT NULL,
    wl VARCHAR(4) NOT NULL,
    min INTEGER NOT NULL,
    pts INTEGER NOT NULL,
    fgm INTEGER,
    fga INTEGER,
    fg_pct DOUBLE PRECISION,
    fg3m INTEGER,
    fg3a INTEGER,
    fg3_pct DOUBLE PRECISION,
    ftm INTEGER,
    fta INTEGER,
    ft_pct DOUBLE PRECISION,
    oreb INTEGER,
    dreb INTEGER,
    reb INTEGER,
    ast INTEGER,
    stl INTEGER,
    blk INTEGER,
    tov INTEGER,
    pf INTEGER,
    plus_minus DOUBLE PRECISION,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (game_id, team_id)
);

CREATE INDEX IF NOT EXISTS idx_bronze_games_date ON bronze.games_raw (game_date);
CREATE INDEX IF NOT EXISTS idx_bronze_games_season ON bronze.games_raw (season);

CREATE TABLE IF NOT EXISTS bronze.player_boxscores_raw (
    game_id VARCHAR(16) NOT NULL,
    player_id BIGINT NOT NULL,
    player_name VARCHAR(128) NOT NULL,
    team_id BIGINT NOT NULL,
    team_abbreviation VARCHAR(10) NOT NULL,
    season VARCHAR(10) NOT NULL,
    game_date DATE NOT NULL,
    matchup VARCHAR(32) NOT NULL,
    wl VARCHAR(4) NOT NULL,
    min DOUBLE PRECISION NOT NULL,
    pts INTEGER NOT NULL,
    fgm INTEGER,
    fga INTEGER,
    fg_pct DOUBLE PRECISION,
    fg3m INTEGER,
    fg3a INTEGER,
    fg3_pct DOUBLE PRECISION,
    ftm INTEGER,
    fta INTEGER,
    ft_pct DOUBLE PRECISION,
    oreb INTEGER,
    dreb INTEGER,
    reb INTEGER,
    ast INTEGER,
    tov INTEGER,
    stl INTEGER,
    blk INTEGER,
    pf INTEGER,
    plus_minus DOUBLE PRECISION,
    nba_fantasy_pts DOUBLE PRECISION,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (game_id, player_id)
);

CREATE INDEX IF NOT EXISTS idx_bronze_player_date ON bronze.player_boxscores_raw (game_date);
CREATE INDEX IF NOT EXISTS idx_bronze_player_season ON bronze.player_boxscores_raw (season);

CREATE TABLE IF NOT EXISTS bronze.schedule_today (
    game_id VARCHAR(16) PRIMARY KEY,
    game_date DATE NOT NULL,
    game_time_utc TIMESTAMPTZ,
    home_team_id BIGINT NOT NULL,
    home_team_tricode VARCHAR(10) NOT NULL,
    away_team_id BIGINT NOT NULL,
    away_team_tricode VARCHAR(10) NOT NULL,
    game_status INTEGER NOT NULL,
    game_status_text VARCHAR(64) NOT NULL,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_bronze_schedule_date ON bronze.schedule_today (game_date);

CREATE TABLE IF NOT EXISTS bronze.injuries_raw (
    id BIGSERIAL PRIMARY KEY,
    report_date DATE NOT NULL,
    fetched_at TIMESTAMPTZ NOT NULL,
    source VARCHAR(32) NOT NULL,
    team_abbreviation VARCHAR(10) NOT NULL,
    player_name VARCHAR(128) NOT NULL,
    status VARCHAR(32) NOT NULL,
    detail TEXT,
    CONSTRAINT uq_bronze_injuries_snapshot UNIQUE (fetched_at, team_abbreviation, player_name)
);

CREATE INDEX IF NOT EXISTS idx_bronze_injuries_date_fetched
    ON bronze.injuries_raw (report_date, fetched_at DESC);
