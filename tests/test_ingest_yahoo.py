from __future__ import annotations

from fsl.db.store import Bar
from fsl.ingest.yahoo import validate_bars


def make_bar(ts: int, close: float, high: float | None = None, low: float | None = None) -> Bar:
    return Bar(
        symbol="ES=F",
        ts=ts,
        open=close,
        high=high if high is not None else close + 1.0,
        low=low if low is not None else close - 1.0,
        close=close,
        volume=100.0,
        source="yahoo",
    )


def test_validate_bars_clean_series_has_no_flags():
    bars = [make_bar(ts, close) for ts, close in [(0, 100.0), (300, 100.5), (600, 100.2)]]
    assert validate_bars(bars) == []


def test_validate_bars_flags_nonpositive_price():
    bars = [make_bar(0, close=0.0)]
    flags = validate_bars(bars)
    assert [f.flag for f in flags] == ["nonpositive_price"]


def test_validate_bars_flags_high_lt_low():
    bars = [make_bar(0, close=100.0, high=99.0, low=101.0)]
    flags = validate_bars(bars)
    assert "high_lt_low" in [f.flag for f in flags]


def test_validate_bars_flags_extreme_return():
    bars = [make_bar(0, close=100.0), make_bar(300, close=200.0)]
    flags = validate_bars(bars)
    assert [(f.ts, f.flag) for f in flags] == [(300, "extreme_return")]


def test_validate_bars_does_not_drop_or_mutate_bars():
    bars = [make_bar(0, close=0.0), make_bar(300, close=100.0)]
    original = list(bars)
    validate_bars(bars)
    assert bars == original
