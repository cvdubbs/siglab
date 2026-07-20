"""Concrete signals plus registration so they can be discovered by name."""

from __future__ import annotations

import pandas as pd

from fsl.features.price import log_return
from fsl.signals.base import Signal


class PriorBarReturn(Signal):
    """Baseline signal: the prior bar's log return, used unchanged as the score."""

    def __init__(self, horizon_bars: int = 1):
        super().__init__(name="prior_bar_return", horizon_bars=horizon_bars)

    def score(self, features: pd.DataFrame) -> pd.Series:
        return log_return(features, periods=1)


_REGISTRY: dict[str, Signal] = {}


def register(signal: Signal) -> Signal:
    _REGISTRY[signal.name] = signal
    return signal


def get(name: str) -> Signal:
    if name not in _REGISTRY:
        raise KeyError(f"Unknown signal: {name!r}. Registered: {sorted(_REGISTRY)}")
    return _REGISTRY[name]


def all_names() -> list[str]:
    return sorted(_REGISTRY)


register(PriorBarReturn())
