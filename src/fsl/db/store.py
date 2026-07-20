"""Read/write helpers for the bars and ingest_log tables.

All writes are idempotent upserts keyed on (symbol, ts, source).
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Iterable, NamedTuple

from fsl.db.schema import apply_schema


class Bar(NamedTuple):
    symbol: str
    ts: int
    open: float
    high: float
    low: float
    close: float
    volume: float | None
    source: str


class BarFlag(NamedTuple):
    symbol: str
    ts: int
    source: str
    flag: str
    detail: str | None


def connect(db_path: str | Path) -> sqlite3.Connection:
    """Open a connection with the schema applied and sane pragmas set."""
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    apply_schema(conn)
    return conn


def upsert_bars(conn: sqlite3.Connection, bars: Iterable[Bar]) -> int:
    """Insert or replace bars, keyed on (symbol, ts, source). Returns row count written."""
    bars = list(bars)
    if not bars:
        return 0
    now = int(time.time())
    with conn:
        conn.executemany(
            """
            INSERT INTO bars (symbol, ts, open, high, low, close, volume, source, ingested_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (symbol, ts, source) DO UPDATE SET
                open = excluded.open,
                high = excluded.high,
                low = excluded.low,
                close = excluded.close,
                volume = excluded.volume,
                ingested_at = excluded.ingested_at
            """,
            [(b.symbol, b.ts, b.open, b.high, b.low, b.close, b.volume, b.source, now) for b in bars],
        )
    return len(bars)


def query_bars(
    conn: sqlite3.Connection,
    symbol: str,
    start_ts: int | None = None,
    end_ts: int | None = None,
    source: str = "yahoo",
) -> list[Bar]:
    """Return bars for a symbol within [start_ts, end_ts], ordered by ts ascending."""
    clauses = ["symbol = ?", "source = ?"]
    params: list[object] = [symbol, source]
    if start_ts is not None:
        clauses.append("ts >= ?")
        params.append(start_ts)
    if end_ts is not None:
        clauses.append("ts <= ?")
        params.append(end_ts)
    where = " AND ".join(clauses)
    rows = conn.execute(
        f"""
        SELECT symbol, ts, open, high, low, close, volume, source
        FROM bars
        WHERE {where}
        ORDER BY ts ASC
        """,
        params,
    ).fetchall()
    return [Bar(*row) for row in rows]


def latest_ts(conn: sqlite3.Connection, symbol: str, source: str = "yahoo") -> int | None:
    """Return the most recent bar timestamp stored for a symbol, or None if empty."""
    row = conn.execute(
        "SELECT MAX(ts) FROM bars WHERE symbol = ? AND source = ?",
        (symbol, source),
    ).fetchone()
    return row[0] if row and row[0] is not None else None


def insert_bar_flags(conn: sqlite3.Connection, flags: Iterable[BarFlag]) -> int:
    """Insert or replace validation flags. Never deletes or alters the underlying bar."""
    flags = list(flags)
    if not flags:
        return 0
    now = int(time.time())
    with conn:
        conn.executemany(
            """
            INSERT INTO bar_flags (symbol, ts, source, flag, detail, flagged_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT (symbol, ts, source, flag) DO UPDATE SET
                detail = excluded.detail,
                flagged_at = excluded.flagged_at
            """,
            [(f.symbol, f.ts, f.source, f.flag, f.detail, now) for f in flags],
        )
    return len(flags)


def query_bar_flags(
    conn: sqlite3.Connection, symbol: str, source: str = "yahoo"
) -> list[BarFlag]:
    """Return all validation flags recorded for a symbol, ordered by ts ascending."""
    rows = conn.execute(
        """
        SELECT symbol, ts, source, flag, detail
        FROM bar_flags
        WHERE symbol = ? AND source = ?
        ORDER BY ts ASC
        """,
        (symbol, source),
    ).fetchall()
    return [BarFlag(*row) for row in rows]


def log_ingest(
    conn: sqlite3.Connection,
    symbol: str,
    start_ts: int | None,
    end_ts: int | None,
    rows: int,
    source: str,
    status: str,
) -> None:
    """Record an ingest run in ingest_log."""
    with conn:
        conn.execute(
            """
            INSERT INTO ingest_log (symbol, start_ts, end_ts, rows, source, ran_at, status)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (symbol, start_ts, end_ts, rows, source, int(time.time()), status),
        )
