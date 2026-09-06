"""Table definitions and migration entry point.

`apply_schema` is idempotent — safe to call on every startup.
"""

from __future__ import annotations

import sqlite3

SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS bars (
        symbol      TEXT NOT NULL,
        ts          INTEGER NOT NULL,
        open        REAL NOT NULL,
        high        REAL NOT NULL,
        low         REAL NOT NULL,
        close       REAL NOT NULL,
        volume      REAL,
        source      TEXT NOT NULL DEFAULT 'yahoo',
        ingested_at INTEGER NOT NULL,
        PRIMARY KEY (symbol, ts, source)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS ingest_log (
        id          INTEGER PRIMARY KEY,
        symbol      TEXT NOT NULL,
        start_ts    INTEGER,
        end_ts      INTEGER,
        rows        INTEGER,
        source      TEXT,
        ran_at      INTEGER NOT NULL,
        status      TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS bar_flags (
        symbol      TEXT NOT NULL,
        ts          INTEGER NOT NULL,
        source      TEXT NOT NULL,
        flag        TEXT NOT NULL,
        detail      TEXT,
        flagged_at  INTEGER NOT NULL,
        PRIMARY KEY (symbol, ts, source, flag),
        FOREIGN KEY (symbol, ts, source) REFERENCES bars (symbol, ts, source)
    )
    """,
    # Read-only convenience view for ad hoc exploration (sqlite3 CLI, notebooks).
    # `ts` itself stays UTC epoch seconds in the base table per the no-mutation /
    # ET-at-display-layer-only rule; this view never adds a stored column.
    """
    CREATE VIEW IF NOT EXISTS bars_readable AS
    SELECT
        symbol,
        ts,
        strftime('%Y-%m-%d %H:%M:%S', ts, 'unixepoch') AS ts_utc,
        open,
        high,
        low,
        close,
        volume,
        source,
        strftime('%Y-%m-%d %H:%M:%S', ingested_at, 'unixepoch') AS ingested_at_utc
    FROM bars
    """,
)


def apply_schema(conn: sqlite3.Connection) -> None:
    """Create all tables/indexes if they don't already exist."""
    with conn:
        for statement in SCHEMA_STATEMENTS:
            conn.execute(statement)
