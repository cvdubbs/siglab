"""Incremental update logic: pull only what's missing for a symbol.

On first run, backfills the full Yahoo-available intraday window in chunks
(Yahoo caps both total history and rows per intraday request). On later
runs, pulls forward from the last stored bar only.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Iterator

from fsl.config import (
    INTRADAY_INTERVAL,
    YAHOO_INTRADAY_CHUNK_DAYS,
    YAHOO_INTRADAY_MAX_DAYS,
)
from fsl.db.store import insert_bar_flags, latest_ts, log_ingest, upsert_bars
from fsl.ingest.base import DataSource
from fsl.ingest.yahoo import frame_to_bars, validate_bars


def _chunk_windows(
    start: datetime, end: datetime, chunk_days: int
) -> Iterator[tuple[datetime, datetime]]:
    """Yield (chunk_start, chunk_end) pairs covering [start, end) in <= chunk_days spans."""
    step = timedelta(days=chunk_days)
    cursor = start
    while cursor < end:
        chunk_end = min(cursor + step, end)
        yield cursor, chunk_end
        cursor = chunk_end


def sync_symbol(
    conn: sqlite3.Connection,
    source: DataSource,
    symbol: str,
    interval: str = INTRADAY_INTERVAL,
    backfill_days: int | None = None,
    chunk_days: int | None = None,
    now: datetime | None = None,
) -> int:
    """Pull missing bars for `symbol`, upsert them, flag bad prints, log the run.

    Defaults to the 5-min/~60-day intraday pattern. Pass `backfill_days` /
    `chunk_days` explicitly to sync a daily-frequency symbol instead (no
    chunking needed since Yahoo doesn't cap daily history the same way).

    Returns the number of bar rows written.
    """
    now = now or datetime.now(timezone.utc)
    backfill_days = backfill_days if backfill_days is not None else YAHOO_INTRADAY_MAX_DAYS
    chunk_days = chunk_days if chunk_days is not None else YAHOO_INTRADAY_CHUNK_DAYS
    last = latest_ts(conn, symbol, source=source.name)

    if last is None:
        window_start = now - timedelta(days=backfill_days)
    else:
        # Re-fetch from the last stored bar forward in case the source revised it.
        window_start = datetime.fromtimestamp(last, tz=timezone.utc)

    total_written = 0
    status = "ok"
    try:
        for chunk_start, chunk_end in _chunk_windows(window_start, now, chunk_days):
            df = source.fetch(symbol, chunk_start, chunk_end, interval)
            bars = frame_to_bars(df, symbol, source=source.name)
            if not bars:
                continue
            total_written += upsert_bars(conn, bars)
            flags = validate_bars(bars)
            if flags:
                insert_bar_flags(conn, flags)
        return total_written
    except Exception:
        status = "error"
        raise
    finally:
        log_ingest(
            conn,
            symbol=symbol,
            start_ts=int(window_start.timestamp()),
            end_ts=int(now.timestamp()),
            rows=total_written,
            source=source.name,
            status=status,
        )
