"""Volume-based features: relative volume, dollar volume, and intraday
volume profile.

Every function is a pure transform, no lookahead: rolling/expanding stats
are computed over PRIOR bars only (via `.shift(1)` before windowing), so a
bar's feature value never depends on its own volume or any future bar's.
"""

from __future__ import annotations

import pandas as pd


def dollar_volume(df: pd.DataFrame) -> pd.Series:
    """close_t * volume_t — a simple liquidity proxy for the bar itself."""
    return (df["close"] * df["volume"]).rename("dollar_volume")


def relative_volume(df: pd.DataFrame, window: int) -> pd.Series:
    """volume_t / (mean volume over the prior `window` bars, excluding t)."""
    prior_mean = df["volume"].rolling(window).mean().shift(1)
    return (df["volume"] / prior_mean).rename("relative_volume")


def volume_zscore(df: pd.DataFrame, window: int) -> pd.Series:
    """(volume_t - prior mean) / prior std, over the prior `window` bars, excluding t."""
    prior_mean = df["volume"].rolling(window).mean().shift(1)
    prior_std = df["volume"].rolling(window).std().shift(1)
    return ((df["volume"] - prior_mean) / prior_std).rename("volume_zscore")


def volume_profile_ratio(
    df: pd.DataFrame, time_of_day: pd.Series, min_periods: int = 5
) -> pd.Series:
    """Current bar's volume relative to the historical average volume at this same
    time-of-day bucket (e.g. `context.minutes_since_midnight_et`), using only
    prior occurrences of that bucket — captures the typical intraday
    U-shaped volume seasonality without lookahead.
    """
    volume = df["volume"]
    baseline = volume.groupby(time_of_day).transform(
        lambda s: s.shift(1).expanding(min_periods=min_periods).mean()
    )
    return (volume / baseline).rename("volume_profile_ratio")
