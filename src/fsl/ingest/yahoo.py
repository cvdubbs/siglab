"""Yahoo Finance bar puller and bar-level validation.

Yahoo intraday data for futures is delayed and occasionally has bad prints.
`validate_bars` flags problems; it never drops or edits a bar — the scheduler
upserts every bar as-is and persists flags separately.
"""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import yfinance as yf

from fsl.config import VALIDATION_MAX_ABS_RETURN
from fsl.db.store import Bar, BarFlag
from fsl.ingest.base import DataSource

_COLUMN_MAP = {"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"}


class YahooDataSource(DataSource):
    name = "yahoo"

    def fetch(self, symbol: str, start: datetime, end: datetime, interval: str) -> pd.DataFrame:
        ticker = yf.Ticker(symbol)
        df = ticker.history(
            start=start, end=end, interval=interval, actions=False, auto_adjust=False
        )
        if df.empty:
            return pd.DataFrame(columns=list(_COLUMN_MAP.values()))
        df = df.rename(columns=_COLUMN_MAP)[list(_COLUMN_MAP.values())]
        df.index = df.index.tz_convert("UTC")
        return df


def frame_to_bars(df: pd.DataFrame, symbol: str, source: str) -> list[Bar]:
    """Convert a standardized OHLCV DataFrame (UTC-indexed) into Bar rows."""
    bars = []
    for ts, row in df.iterrows():
        volume = row.get("volume")
        bars.append(
            Bar(
                symbol=symbol,
                ts=int(ts.timestamp()),
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row["close"]),
                volume=float(volume) if pd.notna(volume) else None,
                source=source,
            )
        )
    return bars


def validate_bars(
    bars: list[Bar], max_abs_return: float = VALIDATION_MAX_ABS_RETURN
) -> list[BarFlag]:
    """Flag bars with non-positive prices, inverted high/low, or an extreme single-bar return.

    `bars` must already be ordered by ts ascending (per-symbol, per-source) for the
    return check to be meaningful.
    """
    flags: list[BarFlag] = []
    prev_close: float | None = None
    for bar in bars:
        reasons = []
        if bar.open <= 0 or bar.high <= 0 or bar.low <= 0 or bar.close <= 0:
            reasons.append("nonpositive_price")
        if bar.high < bar.low:
            reasons.append("high_lt_low")
        if prev_close is not None and prev_close > 0:
            bar_return = abs(bar.close - prev_close) / prev_close
            if bar_return > max_abs_return:
                reasons.append("extreme_return")
        flags.extend(
            BarFlag(symbol=bar.symbol, ts=bar.ts, source=bar.source, flag=reason, detail=None)
            for reason in reasons
        )
        prev_close = bar.close
    return flags
