from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fsl.features.volume import (
    dollar_volume,
    relative_volume,
    volume_profile_ratio,
    volume_zscore,
)


def make_frame(volumes: list[float], closes: list[float] | None = None) -> pd.DataFrame:
    closes = closes or [100.0] * len(volumes)
    return pd.DataFrame(
        {
            "open": closes,
            "high": [c + 1 for c in closes],
            "low": [c - 1 for c in closes],
            "close": closes,
            "volume": volumes,
        },
        index=pd.Index([i * 300 for i in range(len(volumes))], name="ts"),
    )


def test_dollar_volume_hand_computed():
    df = make_frame(volumes=[10.0, 20.0, 30.0], closes=[100.0, 101.0, 102.0])
    result = dollar_volume(df)
    assert list(result) == [1000.0, 2020.0, 3060.0]


def test_relative_volume_hand_computed():
    df = make_frame(volumes=[10.0, 20.0, 15.0, 25.0, 30.0])
    result = relative_volume(df, window=2)

    assert result.iloc[0] != result.iloc[0]  # NaN, no prior window
    assert result.iloc[1] != result.iloc[1]  # NaN, prior window not full yet
    assert result.iloc[2] == pytest.approx(15.0 / 15.0)  # 15 / mean(10,20)
    assert result.iloc[3] == pytest.approx(25.0 / 17.5)  # 25 / mean(20,15)
    assert result.iloc[4] == pytest.approx(30.0 / 20.0)  # 30 / mean(15,25)


def test_volume_zscore_hand_computed():
    df = make_frame(volumes=[10.0, 20.0, 30.0, 40.0])
    result = volume_zscore(df, window=2)

    expected_std = np.std([10.0, 20.0], ddof=1)  # == std([20,30]) == std([30,40])
    assert result.iloc[2] == pytest.approx((30.0 - 15.0) / expected_std)
    assert result.iloc[3] == pytest.approx((40.0 - 25.0) / expected_std)


def test_volume_profile_ratio_hand_computed():
    volumes = [10.0, 20.0, 100.0, 30.0, 200.0]
    df = make_frame(volumes)
    time_of_day = pd.Series(["A", "A", "B", "A", "B"], index=df.index)

    result = volume_profile_ratio(df, time_of_day, min_periods=1)

    assert result.iloc[0] != result.iloc[0]  # NaN, first occurrence of bucket A
    assert result.iloc[1] == pytest.approx(2.0)  # 20 / prior-A-mean(10)
    assert result.iloc[2] != result.iloc[2]  # NaN, first occurrence of bucket B
    assert result.iloc[3] == pytest.approx(2.0)  # 30 / prior-A-mean((10+20)/2=15)
    assert result.iloc[4] == pytest.approx(2.0)  # 200 / prior-B-mean(100)


def test_features_do_not_use_future_volume():
    df_a = make_frame([10.0, 20.0, 15.0, 25.0, 30.0])
    df_b = df_a.copy()
    df_b.loc[df_b.index[-1], "volume"] = 999999.0  # perturb only the final bar

    for fn in (dollar_volume, lambda d: relative_volume(d, window=2), lambda d: volume_zscore(d, window=2)):
        a = fn(df_a)
        b = fn(df_b)
        for i in range(len(df_a) - 1):
            av, bv = a.iloc[i], b.iloc[i]
            assert av == pytest.approx(bv) or (av != av and bv != bv)
