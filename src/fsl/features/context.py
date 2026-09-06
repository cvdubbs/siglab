"""Session/time-of-day context features and cross-asset alignment.

Bars are stored as UTC epoch seconds; session logic cares about US/Eastern,
so conversion happens here, at the feature layer, and nowhere else.

`cross_asset_return` and `merge_asof_daily` both align one series onto
another's bar grid with merge_asof (backward) — each row only sees the other
series' data at or before its own timestamp, so misaligned grids never leak
future information.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fsl.features.price import log_return

ET_ZONE = "America/New_York"
RTH_OPEN_MINUTES = 9 * 60 + 30
RTH_CLOSE_MINUTES = 16 * 60


def _to_eastern(df: pd.DataFrame) -> pd.DatetimeIndex:
    return pd.to_datetime(df.index, unit="s", utc=True).tz_convert(ET_ZONE)


def day_of_week(df: pd.DataFrame) -> pd.Series:
    """0 = Monday ... 6 = Sunday, in US/Eastern."""
    et = _to_eastern(df)
    return pd.Series(et.dayofweek, index=df.index, name="day_of_week")


def minutes_since_midnight_et(df: pd.DataFrame) -> pd.Series:
    """Minutes elapsed since local midnight, in US/Eastern."""
    et = _to_eastern(df)
    minutes = et.hour * 60 + et.minute
    return pd.Series(minutes, index=df.index, name="minutes_since_midnight_et")


def minutes_since_rth_open(df: pd.DataFrame) -> pd.Series:
    """Minutes since 9:30 ET of the current trading day; negative before the open."""
    et = _to_eastern(df)
    minutes = et.hour * 60 + et.minute - RTH_OPEN_MINUTES
    return pd.Series(minutes, index=df.index, name="minutes_since_rth_open")


def is_rth(df: pd.DataFrame) -> pd.Series:
    """True for bars within 9:30-16:00 ET on a weekday (ES/NQ trade nearly 23h/day)."""
    et = _to_eastern(df)
    minutes = et.hour * 60 + et.minute
    in_session = (minutes >= RTH_OPEN_MINUTES) & (minutes < RTH_CLOSE_MINUTES)
    weekday = et.dayofweek < 5
    return pd.Series(in_session & weekday, index=df.index, name="is_rth")


def next_rth_open(after: pd.Timestamp) -> pd.Timestamp:
    """The next RTH open (9:30 ET) strictly after `after`, skipping weekends.

    Does not account for exchange holidays. `after` must be tz-aware; it is
    converted to ET before comparison.
    """
    et = after.tz_convert(ET_ZONE)
    open_today = et.normalize() + pd.Timedelta(minutes=RTH_OPEN_MINUTES)
    candidate = open_today if et < open_today else open_today + pd.Timedelta(days=1)
    while candidate.dayofweek >= 5:  # Saturday=5, Sunday=6
        candidate += pd.Timedelta(days=1)
    return candidate


def session_features(df: pd.DataFrame) -> pd.DataFrame:
    """Bundle the standard session/time-of-day features into one frame."""
    return pd.DataFrame(
        {
            "day_of_week": day_of_week(df),
            "minutes_since_midnight_et": minutes_since_midnight_et(df),
            "minutes_since_rth_open": minutes_since_rth_open(df),
            "is_rth": is_rth(df),
        }
    )


def _asof_align(primary_index: pd.Index, other_ts: np.ndarray, other_values: np.ndarray) -> pd.Series:
    """Backward as-of merge: each primary ts gets the most recent other value at or before it."""
    left = pd.DataFrame({"ts": primary_index.to_numpy()}).sort_values("ts")
    right = pd.DataFrame({"ts": other_ts, "value": other_values}).sort_values("ts")
    merged = pd.merge_asof(left, right, on="ts", direction="backward")
    return merged.set_index("ts")["value"].reindex(primary_index)


def cross_asset_return(primary: pd.DataFrame, other: pd.DataFrame, periods: int = 1) -> pd.Series:
    """The `other` asset's return, as-of-joined onto `primary`'s bar grid.

    Each `primary` row is matched to the most recent `other` row at or before
    its own ts (merge_asof, direction="backward"), so a future bar in `other`
    can never leak into an earlier `primary` row.
    """
    other_return = log_return(other, periods=periods)
    aligned = _asof_align(primary.index, other.index.to_numpy(), other_return.to_numpy())
    return aligned.rename("cross_asset_return")


def merge_asof_daily(primary: pd.DataFrame, daily: pd.DataFrame, column: str = "close") -> pd.Series:
    """As-of merge a daily series onto `primary`'s intraday grid using only
    FULLY COMPLETED daily bars — never the current, still-open trading day.

    `daily[column]` is shifted by one row before the merge, so an intraday bar
    on day D sees day D-1's value, not day D's own (not-yet-known) value —
    the safe convention for daily fundamentals/macro data (e.g. prior-day VIX
    close), per the no-lookahead rule for merging daily data onto intraday bars.
    """
    completed = daily[column].shift(1)
    aligned = _asof_align(primary.index, daily.index.to_numpy(), completed.to_numpy())
    return aligned.rename(f"{column}_prior_daily")
