"""Signal interface: a fit-free transform from features to a bullishness score."""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class Signal(ABC):
    """Declares a forward horizon and produces a score per bar.

    Higher score = more bullish over `horizon_bars` forward bars. No fitting,
    no persisted state — `score` is a pure function of the features it's given.
    """

    def __init__(self, name: str, horizon_bars: int):
        self.name = name
        self.horizon_bars = horizon_bars

    @abstractmethod
    def score(self, features: pd.DataFrame) -> pd.Series:
        """Return a score Series aligned to features.index."""
        raise NotImplementedError
