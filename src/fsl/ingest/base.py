"""Abstract interface for market data providers.

Implementations fetch OHLCV bars for a symbol/interval/date range and return
them as a pandas DataFrame indexed by UTC-aware timestamps with columns
`open`, `high`, `low`, `close`, `volume`. This lets a non-Yahoo provider
slot in later without touching the DB or scheduler layers.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime

import pandas as pd

OHLCV_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close", "volume")


class DataSource(ABC):
    name: str

    @abstractmethod
    def fetch(self, symbol: str, start: datetime, end: datetime, interval: str) -> pd.DataFrame:
        """Return OHLCV bars for `symbol` in [start, end), UTC-indexed, columns per OHLCV_COLUMNS."""
        raise NotImplementedError
