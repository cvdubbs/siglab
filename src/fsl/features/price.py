"""Price-based features: returns, ranges, gaps, VWAP distance.

Every function is a pure transform: it takes a bars DataFrame indexed by UTC
epoch-second `ts` (ascending) with columns open/high/low/close/volume, and
returns a Series/DataFrame aligned to that same index. No DB access, no
hidden state. No lookahead — every row uses only its own bar and earlier ones.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from fsl.db.store import Bar


def bars_to_frame(bars: Iterable[Bar]) -> pd.DataFrame:
    """Adapt DB Bar rows (already ordered by ts) into a feature-ready DataFrame."""
    bars = list(bars)
    return pd.DataFrame(
        {
            "open": [b.open for b in bars],
            "high": [b.high for b in bars],
            "low": [b.low for b in bars],
            "close": [b.close for b in bars],
            "volume": [b.volume for b in bars],
        },
        index=pd.Index([b.ts for b in bars], name="ts"),
    )


def restrict_to_recent(df: pd.DataFrame, lookback_days: float) -> pd.DataFrame:
    """Keep only bars within `lookback_days` of the frame's own last timestamp.

    Useful for fitting a model on data close to a forecast target rather than
    the full history, without needing to know "now" from outside the frame.
    """
    if df.empty:
        return df
    cutoff = df.index[-1] - int(lookback_days * 86400)
    return df[df.index >= cutoff]


def log_return(df: pd.DataFrame, periods: int = 1) -> pd.Series:
    """log(close_t / close_{t-periods}). First `periods` rows are NaN."""
    return np.log(df["close"] / df["close"].shift(periods)).rename("log_return")


def pct_return(df: pd.DataFrame, periods: int = 1) -> pd.Series:
    """(close_t - close_{t-periods}) / close_{t-periods}."""
    return df["close"].pct_change(periods=periods).rename("pct_return")


def true_range(df: pd.DataFrame) -> pd.Series:
    """max(high-low, |high-prev_close|, |low-prev_close|). First row uses high-low only."""
    prev_close = df["close"].shift(1)
    ranges = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    )
    return ranges.max(axis=1).rename("true_range")


def gap(df: pd.DataFrame) -> pd.Series:
    """(open_t - close_{t-1}) / close_{t-1} — the jump between consecutive bars."""
    prev_close = df["close"].shift(1)
    return ((df["open"] - prev_close) / prev_close).rename("gap")


def rolling_vwap(df: pd.DataFrame, window: int) -> pd.Series:
    """Volume-weighted average price over a trailing `window` bars, inclusive of t."""
    typical_price = (df["high"] + df["low"] + df["close"]) / 3.0
    pv = typical_price * df["volume"]
    return (pv.rolling(window).sum() / df["volume"].rolling(window).sum()).rename("vwap")


def vwap_distance(df: pd.DataFrame, window: int) -> pd.Series:
    """(close_t - vwap_t) / vwap_t, using the trailing-window VWAP."""
    vwap = rolling_vwap(df, window)
    return ((df["close"] - vwap) / vwap).rename("vwap_distance")
