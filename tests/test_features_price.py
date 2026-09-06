from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fsl.db.store import Bar
from fsl.features.price import (
    bars_to_frame,
    gap,
    log_return,
    pct_return,
    restrict_to_recent,
    rolling_vwap,
    true_range,
    vwap_distance,
)


def make_frame(rows: list[tuple[float, float, float, float, float]]) -> pd.DataFrame:
    """rows of (open, high, low, close, volume), ts = 0, 300, 600, ..."""
    return pd.DataFrame(
        {
            "open": [r[0] for r in rows],
            "high": [r[1] for r in rows],
            "low": [r[2] for r in rows],
            "close": [r[3] for r in rows],
            "volume": [r[4] for r in rows],
        },
        index=pd.Index([i * 300 for i in range(len(rows))], name="ts"),
    )


def test_bars_to_frame_converts_and_indexes_by_ts():
    bars = [
        Bar(symbol="ES=F", ts=100, open=1, high=2, low=0.5, close=1.5, volume=10, source="yahoo"),
        Bar(symbol="ES=F", ts=400, open=1.5, high=2.5, low=1, close=2, volume=20, source="yahoo"),
    ]
    df = bars_to_frame(bars)
    assert list(df.index) == [100, 400]
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert df.loc[400, "close"] == 2


def test_log_return_hand_computed():
    df = make_frame([(0, 0, 0, 100.0, 0), (0, 0, 0, 110.0, 0), (0, 0, 0, 121.0, 0)])
    result = log_return(df, periods=1)
    assert result.iloc[0] != result.iloc[0]  # NaN, no prior bar
    assert result.iloc[1] == pytest.approx(np.log(1.1))
    assert result.iloc[2] == pytest.approx(np.log(1.1))


def test_pct_return_hand_computed():
    df = make_frame([(0, 0, 0, 100.0, 0), (0, 0, 0, 105.0, 0)])
    result = pct_return(df, periods=1)
    assert result.iloc[1] == pytest.approx(0.05)


def test_true_range_hand_computed():
    df = make_frame(
        [
            (0, 101, 99, 100, 0),  # no prev close -> TR = high-low = 2
            (0, 105, 100, 103, 0),  # prev_close=100 -> max(5, 5, 0) = 5
            (0, 104, 101, 102, 0),  # prev_close=103 -> max(3, 1, 2) = 3
        ]
    )
    result = true_range(df)
    assert result.iloc[0] == pytest.approx(2.0)
    assert result.iloc[1] == pytest.approx(5.0)
    assert result.iloc[2] == pytest.approx(3.0)


def test_gap_hand_computed():
    df = make_frame(
        [
            (100.0, 101, 99, 100.0, 0),
            (100.5, 105, 100, 103.0, 0),  # prev_close=100 -> (100.5-100)/100 = 0.005
            (103.2, 104, 101, 102.0, 0),  # prev_close=103 -> (103.2-103)/103
        ]
    )
    result = gap(df)
    assert result.iloc[0] != result.iloc[0]  # NaN, no prior bar
    assert result.iloc[1] == pytest.approx(0.005)
    assert result.iloc[2] == pytest.approx((103.2 - 103.0) / 103.0)


def test_rolling_vwap_and_distance_hand_computed():
    # typical price = (h+l+c)/3, pv = typical*volume
    df = make_frame(
        [
            (0, 101, 99, 100, 10),   # typical=100,      pv=1000
            (0, 105, 100, 103, 20),  # typical=102.66667, pv=2053.33333
            (0, 104, 101, 102, 30),  # typical=102.33333, pv=3070
        ]
    )
    vwap = rolling_vwap(df, window=2)
    assert vwap.iloc[0] != vwap.iloc[0]  # NaN, window not full

    expected_vwap_1 = (1000 + 2053.33333333) / (10 + 20)
    assert vwap.iloc[1] == pytest.approx(expected_vwap_1, rel=1e-6)

    expected_vwap_2 = (2053.33333333 + 3070) / (20 + 30)
    assert vwap.iloc[2] == pytest.approx(expected_vwap_2, rel=1e-6)

    dist = vwap_distance(df, window=2)
    assert dist.iloc[1] == pytest.approx((103 - expected_vwap_1) / expected_vwap_1, rel=1e-6)
    assert dist.iloc[2] == pytest.approx((102 - expected_vwap_2) / expected_vwap_2, rel=1e-6)


def test_features_do_not_use_future_bars():
    # Changing a later bar must not change an earlier feature value (no lookahead).
    df_a = make_frame([(0, 101, 99, 100, 10), (0, 105, 100, 103, 20), (0, 104, 101, 102, 30)])
    df_b = df_a.copy()
    df_b.loc[df_b.index[-1], "close"] = 9999.0
    df_b.loc[df_b.index[-1], "high"] = 9999.0
    df_b.loc[df_b.index[-1], "low"] = 9999.0

    for fn in (log_return, pct_return, true_range, gap):
        a = fn(df_a)
        b = fn(df_b)
        assert a.iloc[0] == b.iloc[0] or (a.iloc[0] != a.iloc[0] and b.iloc[0] != b.iloc[0])
        assert a.iloc[1] == pytest.approx(b.iloc[1])


def make_daily_frame(n_days: int) -> pd.DataFrame:
    day = 86400
    closes = [100.0 + i for i in range(n_days)]
    return pd.DataFrame(
        {
            "open": closes,
            "high": [c + 1 for c in closes],
            "low": [c - 1 for c in closes],
            "close": closes,
            "volume": [10.0] * n_days,
        },
        index=pd.Index([i * day for i in range(n_days)], name="ts"),
    )


def test_restrict_to_recent_hand_computed():
    df = make_daily_frame(10)  # ts = 0, 1d, 2d, ..., 9d
    result = restrict_to_recent(df, lookback_days=3)
    # cutoff = last ts (9d) - 3d = 6d -> keep ts in {6d, 7d, 8d, 9d}
    assert list(result.index) == [6 * 86400, 7 * 86400, 8 * 86400, 9 * 86400]


def test_restrict_to_recent_zero_lookback_keeps_only_last_ts_bucket():
    df = make_daily_frame(5)
    result = restrict_to_recent(df, lookback_days=0)
    assert list(result.index) == [4 * 86400]  # only ts == last ts qualifies


def test_restrict_to_recent_lookback_exceeding_full_range_keeps_everything():
    df = make_daily_frame(5)
    result = restrict_to_recent(df, lookback_days=100)
    assert len(result) == len(df)


def test_restrict_to_recent_empty_frame_returns_empty():
    df = make_daily_frame(0)
    result = restrict_to_recent(df, lookback_days=5)
    assert result.empty
