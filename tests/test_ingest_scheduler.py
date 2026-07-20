from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from fsl.db.store import connect, latest_ts
from fsl.ingest import scheduler
from fsl.ingest.base import DataSource


class FakeDataSource(DataSource):
    name = "fake"

    def __init__(self):
        self.calls: list[tuple[str, datetime, datetime]] = []

    _FREQ = {"5m": "5min", "1d": "1D"}

    def fetch(self, symbol, start, end, interval):
        self.calls.append((symbol, start, end))
        idx = pd.date_range(
            start=start, end=end, freq=self._FREQ.get(interval, interval), inclusive="left", tz="UTC"
        )
        if len(idx) == 0:
            return pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        closes = [100.0 + i * 0.01 for i in range(len(idx))]
        return pd.DataFrame(
            {
                "open": closes,
                "high": [c + 0.05 for c in closes],
                "low": [c - 0.05 for c in closes],
                "close": closes,
                "volume": [10.0] * len(idx),
            },
            index=idx,
        )


class FailingDataSource(DataSource):
    name = "fake"

    def fetch(self, symbol, start, end, interval):
        raise RuntimeError("network down")


@pytest.fixture
def conn():
    connection = connect(":memory:")
    yield connection
    connection.close()


@pytest.fixture(autouse=True)
def small_backfill_window(monkeypatch):
    # Keep test data volumes small: 1-day backfill, 1-day chunks.
    monkeypatch.setattr(scheduler, "YAHOO_INTRADAY_MAX_DAYS", 1)
    monkeypatch.setattr(scheduler, "YAHOO_INTRADAY_CHUNK_DAYS", 1)


def test_first_run_backfills_full_window(conn):
    source = FakeDataSource()
    now = datetime(2026, 7, 19, 12, 0, tzinfo=timezone.utc)

    written = scheduler.sync_symbol(conn, source, "ES=F", now=now)

    assert written == 24 * 60 // 5  # one day of 5-min bars
    assert latest_ts(conn, "ES=F", source="fake") is not None
    log_row = conn.execute("SELECT status, rows FROM ingest_log").fetchone()
    assert log_row == ("ok", written)


def test_backfill_is_chunked(conn, monkeypatch):
    source = FakeDataSource()
    now = datetime(2026, 7, 19, 12, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(scheduler, "YAHOO_INTRADAY_MAX_DAYS", 3)
    monkeypatch.setattr(scheduler, "YAHOO_INTRADAY_CHUNK_DAYS", 1)

    scheduler.sync_symbol(conn, source, "ES=F", now=now)

    assert len(source.calls) == 3


def test_second_run_pulls_only_forward(conn):
    source = FakeDataSource()
    now = datetime(2026, 7, 19, 12, 0, tzinfo=timezone.utc)
    scheduler.sync_symbol(conn, source, "ES=F", now=now)

    later = now + timedelta(minutes=30)
    source.calls.clear()
    written = scheduler.sync_symbol(conn, source, "ES=F", now=later)

    # Only refetches from the last stored bar forward, not the whole window again.
    assert written <= 30 // 5 + 1
    _, call_start, call_end = source.calls[0]
    assert call_end == later
    assert (later - call_start) < timedelta(days=1)


def test_no_duplicate_rows_across_runs(conn):
    source = FakeDataSource()
    now = datetime(2026, 7, 19, 12, 0, tzinfo=timezone.utc)
    scheduler.sync_symbol(conn, source, "ES=F", now=now)
    scheduler.sync_symbol(conn, source, "ES=F", now=now)  # re-run with identical window

    count = conn.execute("SELECT COUNT(*) FROM bars WHERE symbol = 'ES=F'").fetchone()[0]
    assert count == 24 * 60 // 5


def test_failed_pull_logs_error_status_and_raises(conn):
    source = FailingDataSource()
    now = datetime(2026, 7, 19, 12, 0, tzinfo=timezone.utc)

    with pytest.raises(RuntimeError):
        scheduler.sync_symbol(conn, source, "ES=F", now=now)

    status = conn.execute("SELECT status FROM ingest_log").fetchone()[0]
    assert status == "error"


def test_daily_symbol_backfills_single_unchunked_window(conn):
    source = FakeDataSource()
    now = datetime(2026, 7, 19, 12, 0, tzinfo=timezone.utc)

    written = scheduler.sync_symbol(
        conn, source, "^VIX", interval="1d", backfill_days=10, chunk_days=10, now=now
    )

    assert written == 10  # 10 daily bars, one unchunked call
    assert len(source.calls) == 1
    assert latest_ts(conn, "^VIX", source="fake") is not None


def test_daily_symbol_second_run_pulls_only_forward(conn):
    source = FakeDataSource()
    now = datetime(2026, 7, 19, 12, 0, tzinfo=timezone.utc)
    scheduler.sync_symbol(conn, source, "^VIX", interval="1d", backfill_days=10, chunk_days=10, now=now)

    later = now + timedelta(days=2)
    source.calls.clear()
    scheduler.sync_symbol(conn, source, "^VIX", interval="1d", backfill_days=10, chunk_days=10, now=later)

    _, call_start, call_end = source.calls[0]
    assert call_end == later
    assert (later - call_start) < timedelta(days=10)
