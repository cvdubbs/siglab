from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from fsl.features.context import (
    cross_asset_return,
    day_of_week,
    is_rth,
    merge_asof_daily,
    minutes_since_midnight_et,
    minutes_since_rth_open,
    next_rth_open,
    session_features,
)

ET = ZoneInfo("America/New_York")


def et_ts(year: int, month: int, day: int, hour: int, minute: int) -> tuple[int, int]:
    """Return (utc epoch seconds, stdlib weekday) for a wall-clock time in US/Eastern."""
    dt = datetime(year, month, day, hour, minute, tzinfo=ET)
    return int(dt.timestamp()), dt.weekday()


def make_frame(ts_list: list[int], closes: list[float] | None = None) -> pd.DataFrame:
    closes = closes or [100.0] * len(ts_list)
    return pd.DataFrame(
        {
            "open": closes,
            "high": [c + 1 for c in closes],
            "low": [c - 1 for c in closes],
            "close": closes,
            "volume": [10.0] * len(ts_list),
        },
        index=pd.Index(ts_list, name="ts"),
    )


def test_day_of_week_matches_stdlib_weekday():
    ts, expected_weekday = et_ts(2026, 7, 20, 9, 35)  # a Monday in ET
    df = make_frame([ts])
    assert day_of_week(df).iloc[0] == expected_weekday


def test_minutes_since_midnight_et_hand_computed():
    ts, _ = et_ts(2026, 7, 20, 9, 35)
    df = make_frame([ts])
    assert minutes_since_midnight_et(df).iloc[0] == 9 * 60 + 35


def test_minutes_since_rth_open_hand_computed():
    ts, _ = et_ts(2026, 7, 20, 9, 35)
    df = make_frame([ts])
    assert minutes_since_rth_open(df).iloc[0] == 5


def test_minutes_since_rth_open_negative_before_open():
    ts, _ = et_ts(2026, 7, 20, 8, 0)
    df = make_frame([ts])
    assert minutes_since_rth_open(df).iloc[0] == -90


def test_is_rth_true_during_session():
    ts, _ = et_ts(2026, 7, 20, 10, 0)  # Monday 10:00 ET
    df = make_frame([ts])
    assert bool(is_rth(df).iloc[0]) is True


def test_is_rth_false_overnight():
    ts, _ = et_ts(2026, 7, 20, 2, 0)  # Monday 2am ET — overnight session
    df = make_frame([ts])
    assert bool(is_rth(df).iloc[0]) is False


def test_is_rth_false_on_weekend():
    ts, weekday = et_ts(2026, 7, 25, 10, 0)
    assert weekday == 5  # Saturday
    df = make_frame([ts])
    assert bool(is_rth(df).iloc[0]) is False


def test_session_features_bundles_all_columns():
    ts, _ = et_ts(2026, 7, 20, 10, 0)
    df = make_frame([ts])
    features = session_features(df)
    assert set(features.columns) == {
        "day_of_week",
        "minutes_since_midnight_et",
        "minutes_since_rth_open",
        "is_rth",
    }


def test_cross_asset_return_no_lookahead_from_future_other_bar():
    primary = make_frame([0, 300, 600, 900])

    # `other` has a large jump only visible at ts=900; primary's ts=600 row must not see it.
    other = make_frame([0, 300, 900], closes=[100.0, 110.0, 500.0])

    result = cross_asset_return(primary, other, periods=1)

    assert result.loc[600] == pytest.approx(np.log(110.0 / 100.0))
    assert result.loc[900] == pytest.approx(np.log(500.0 / 110.0))
    assert result.loc[0] != result.loc[0]  # NaN — no prior `other` bar


def test_cross_asset_return_matches_primary_index():
    primary = make_frame([0, 300, 600])
    other = make_frame([0, 300, 600], closes=[50.0, 55.0, 60.5])

    result = cross_asset_return(primary, other, periods=1)

    assert list(result.index) == [0, 300, 600]
    assert result.loc[300] == pytest.approx(np.log(55.0 / 50.0))
    assert result.loc[600] == pytest.approx(np.log(60.5 / 55.0))


def test_merge_asof_daily_uses_only_completed_prior_day():
    day = 86400
    daily = make_frame([0, day, 2 * day], closes=[10.0, 20.0, 30.0])

    # one intraday bar per day: early in day0, mid day1, mid day2
    primary = make_frame([1000, day + 40000, 2 * day + 40000])

    result = merge_asof_daily(primary, daily, column="close")

    assert result.iloc[0] != result.iloc[0]  # day0: no completed prior day yet
    assert result.iloc[1] == pytest.approx(10.0)  # day1: sees day0's close
    assert result.iloc[2] == pytest.approx(20.0)  # day2: sees day1's close, not day2's own


def test_merge_asof_daily_does_not_leak_same_day_close():
    day = 86400
    daily = make_frame([0, day], closes=[10.0, 999.0])  # day1's own close is 999

    # intraday bar right after day1 opens, long before day1 actually closes
    primary = make_frame([day + 60])

    result = merge_asof_daily(primary, daily, column="close")

    assert result.iloc[0] == pytest.approx(10.0)  # day0's close, NOT day1's own 999
    assert result.iloc[0] != pytest.approx(999.0)


def et_timestamp(year: int, month: int, day: int, hour: int, minute: int) -> pd.Timestamp:
    return pd.Timestamp(datetime(year, month, day, hour, minute, tzinfo=ET))


def test_next_rth_open_same_day_before_open():
    after = et_timestamp(2026, 8, 24, 6, 0)  # Monday 6am ET, before 9:30 open
    result = next_rth_open(after)
    assert result == et_timestamp(2026, 8, 24, 9, 30)


def test_next_rth_open_rolls_to_next_day_after_open():
    after = et_timestamp(2026, 8, 24, 9, 30)  # exactly at Monday's open
    result = next_rth_open(after)
    assert result == et_timestamp(2026, 8, 25, 9, 30)


def test_next_rth_open_rolls_over_weekend():
    after = et_timestamp(2026, 8, 21, 16, 0)  # Friday 4pm ET
    result = next_rth_open(after)
    assert result == et_timestamp(2026, 8, 24, 9, 30)  # skips Sat/Sun to Monday


def test_next_rth_open_converts_from_utc():
    after = pd.Timestamp("2026-08-24 12:00:00", tz="UTC")  # 8am ET, before open
    result = next_rth_open(after)
    assert result == et_timestamp(2026, 8, 24, 9, 30)
