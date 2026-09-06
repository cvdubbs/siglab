from __future__ import annotations

import sqlite3

import pytest

from fsl.db.store import (
    Bar,
    BarFlag,
    connect,
    insert_bar_flags,
    latest_ts,
    log_ingest,
    query_bar_flags,
    query_bars,
    upsert_bars,
)


@pytest.fixture
def conn():
    connection = connect(":memory:")
    yield connection
    connection.close()


def make_bar(ts: int, close: float = 100.0, symbol: str = "ES=F", source: str = "yahoo") -> Bar:
    return Bar(
        symbol=symbol,
        ts=ts,
        open=close - 0.5,
        high=close + 1.0,
        low=close - 1.0,
        close=close,
        volume=1000.0,
        source=source,
    )


def test_apply_schema_creates_tables(conn: sqlite3.Connection):
    tables = {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    }
    assert {"bars", "ingest_log"} <= tables


def test_bars_readable_view_converts_ts_to_utc_datetime(conn: sqlite3.Connection):
    upsert_bars(conn, [make_bar(1_700_000_000)])  # 2023-11-14 22:13:20 UTC

    row = conn.execute(
        "SELECT ts, ts_utc FROM bars_readable WHERE symbol = 'ES=F'"
    ).fetchone()

    assert row == (1_700_000_000, "2023-11-14 22:13:20")


def test_upsert_bars_inserts_rows(conn: sqlite3.Connection):
    bars = [make_bar(ts) for ts in (1_700_000_000, 1_700_000_300, 1_700_000_600)]
    written = upsert_bars(conn, bars)
    assert written == 3

    result = query_bars(conn, "ES=F")
    assert [b.ts for b in result] == [1_700_000_000, 1_700_000_300, 1_700_000_600]
    assert result[0].close == 100.0


def test_upsert_bars_is_idempotent_no_duplicates(conn: sqlite3.Connection):
    bar = make_bar(1_700_000_000)
    upsert_bars(conn, [bar])
    upsert_bars(conn, [bar])  # re-run the same pull

    count = conn.execute("SELECT COUNT(*) FROM bars").fetchone()[0]
    assert count == 1


def test_upsert_bars_revision_updates_existing_row(conn: sqlite3.Connection):
    upsert_bars(conn, [make_bar(1_700_000_000, close=100.0)])
    upsert_bars(conn, [make_bar(1_700_000_000, close=101.5)])  # source revises the bar

    result = query_bars(conn, "ES=F")
    assert len(result) == 1
    assert result[0].close == 101.5


def test_query_bars_filters_by_symbol_and_range(conn: sqlite3.Connection):
    upsert_bars(
        conn,
        [
            make_bar(1_700_000_000, symbol="ES=F"),
            make_bar(1_700_000_300, symbol="ES=F"),
            make_bar(1_700_000_600, symbol="ES=F"),
            make_bar(1_700_000_300, symbol="NQ=F"),
        ],
    )

    es_bars = query_bars(conn, "ES=F", start_ts=1_700_000_300, end_ts=1_700_000_600)
    assert [b.ts for b in es_bars] == [1_700_000_300, 1_700_000_600]

    nq_bars = query_bars(conn, "NQ=F")
    assert len(nq_bars) == 1


def test_latest_ts_returns_none_when_empty(conn: sqlite3.Connection):
    assert latest_ts(conn, "ES=F") is None


def test_latest_ts_returns_max(conn: sqlite3.Connection):
    upsert_bars(conn, [make_bar(1_700_000_000), make_bar(1_700_000_600)])
    assert latest_ts(conn, "ES=F") == 1_700_000_600


def test_insert_bar_flags_round_trips(conn: sqlite3.Connection):
    upsert_bars(conn, [make_bar(1_700_000_000, close=0.0)])
    flag = BarFlag(symbol="ES=F", ts=1_700_000_000, source="yahoo", flag="nonpositive_price", detail=None)

    insert_bar_flags(conn, [flag])

    flags = query_bar_flags(conn, "ES=F")
    assert flags == [flag]


def test_insert_bar_flags_does_not_alter_bars(conn: sqlite3.Connection):
    upsert_bars(conn, [make_bar(1_700_000_000, close=0.0)])
    insert_bar_flags(
        conn,
        [BarFlag(symbol="ES=F", ts=1_700_000_000, source="yahoo", flag="nonpositive_price", detail=None)],
    )

    bars = query_bars(conn, "ES=F")
    assert len(bars) == 1  # flagged, not dropped
    assert bars[0].close == 0.0


def test_log_ingest_records_run(conn: sqlite3.Connection):
    log_ingest(conn, "ES=F", 1_700_000_000, 1_700_000_600, rows=3, source="yahoo", status="ok")

    row = conn.execute("SELECT symbol, rows, status FROM ingest_log").fetchone()
    assert row == ("ES=F", 3, "ok")
