"""PostgreSQL connection and idempotent Bronze upsert helpers."""

from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel
from sqlalchemy import MetaData, Table, create_engine, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.engine import Engine

from src.config import settings
from src.ingestion.schemas import (
    InjuryReportRaw,
    PlayerBoxscoreRaw,
    ScheduleGameRaw,
    TeamGameRaw,
)

SQL_BRONZE_DDL = Path(__file__).resolve().parents[2] / "sql" / "create_bronze_tables.sql"


def get_engine() -> Engine:
    """Create a SQLAlchemy engine targeting the configured PostgreSQL warehouse."""
    return create_engine(settings.database_url, pool_pre_ping=True)


def ensure_bronze_tables(engine: Engine) -> None:
    """Execute idempotent Bronze schema and table creation DDL."""
    ddl = SQL_BRONZE_DDL.read_text(encoding="utf-8")
    with engine.begin() as conn:
        for statement in ddl.split(";"):
            stmt = statement.strip()
            if stmt:
                conn.execute(text(stmt))


def _chunked_upsert(
    engine: Engine,
    table_name: str,
    schema: str,
    records: Sequence[BaseModel],
    conflict_columns: Sequence[str],
    do_update: bool = True,
    chunk_size: int = 500,
) -> int:
    """Perform batched PostgreSQL INSERT ... ON CONFLICT upsert or do-nothing."""
    if not records:
        return 0

    metadata = MetaData(schema=schema)
    table = Table(table_name, metadata, autoload_with=engine)

    # Deduplicate by conflict key within the payload so PostgreSQL ON CONFLICT
    # never raises CardinalityViolation ("affect row a second time").
    deduped: dict[tuple[object, ...], dict[str, object]] = {}
    for record in records:
        row = record.model_dump()
        key = tuple(row[col] for col in conflict_columns)
        deduped[key] = row
    rows = list(deduped.values())

    total = 0
    with engine.begin() as conn:
        for idx in range(0, len(rows), chunk_size):
            batch = rows[idx : idx + chunk_size]
            stmt = pg_insert(table).values(batch)
            if do_update:
                update_cols = {
                    col.name: stmt.excluded[col.name]
                    for col in table.columns
                    if col.name not in conflict_columns and col.name != "ingested_at"
                }
                if "ingested_at" in table.c:
                    update_cols["ingested_at"] = text("NOW()")
                stmt = stmt.on_conflict_do_update(
                    index_elements=list(conflict_columns),
                    set_=update_cols,
                )
                conn.execute(stmt)
                total += len(batch)
            else:
                stmt = stmt.on_conflict_do_nothing(
                    index_elements=list(conflict_columns)
                ).returning(text("1"))
                inserted_rows = conn.execute(stmt).fetchall()
                total += len(inserted_rows)
    return total


def upsert_games(engine: Engine, records: Sequence[TeamGameRaw]) -> int:
    """Idempotently upsert team game box scores into bronze.games_raw."""
    return _chunked_upsert(
        engine=engine,
        table_name="games_raw",
        schema="bronze",
        records=records,
        conflict_columns=("game_id", "team_id"),
        do_update=True,
    )


def upsert_player_boxscores(engine: Engine, records: Sequence[PlayerBoxscoreRaw]) -> int:
    """Idempotently upsert player box scores into bronze.player_boxscores_raw."""
    return _chunked_upsert(
        engine=engine,
        table_name="player_boxscores_raw",
        schema="bronze",
        records=records,
        conflict_columns=("game_id", "player_id"),
        do_update=True,
    )


def upsert_schedule_today(engine: Engine, records: Sequence[ScheduleGameRaw]) -> int:
    """Idempotently upsert today's scheduled games into bronze.schedule_today."""
    return _chunked_upsert(
        engine=engine,
        table_name="schedule_today",
        schema="bronze",
        records=records,
        conflict_columns=("game_id",),
        do_update=True,
    )


def insert_injuries(engine: Engine, records: Sequence[InjuryReportRaw]) -> int:
    """Insert injury snapshot rows into bronze.injuries_raw ignoring duplicates."""
    return _chunked_upsert(
        engine=engine,
        table_name="injuries_raw",
        schema="bronze",
        records=records,
        conflict_columns=("fetched_at", "team_abbreviation", "player_name"),
        do_update=False,
    )
