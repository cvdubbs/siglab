"""Evaluate a signal's predictive power: IC, hit rate, forward-return by
quantile, and stability across time (and, once regime data exists, across
regimes such as high/low VIX via `ic_by_regime`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from fsl.signals.base import Signal


def forward_return(price_df: pd.DataFrame, horizon_bars: int) -> pd.Series:
    """log(close_{t+horizon} / close_t) — the evaluation TARGET, never a feature.

    The trailing `horizon_bars` rows are NaN (no future bar to measure against).
    """
    return np.log(price_df["close"].shift(-horizon_bars) / price_df["close"]).rename(
        "forward_return"
    )


def information_coefficient(scores: pd.Series, returns: pd.Series) -> float:
    """Spearman rank correlation between score and forward return."""
    aligned = pd.concat([scores.rename("score"), returns.rename("return")], axis=1).dropna()
    if len(aligned) < 2:
        return float("nan")
    ic, _ = spearmanr(aligned["score"], aligned["return"])
    return float(ic)


def hit_rate(scores: pd.Series, returns: pd.Series) -> float:
    """Fraction of bars where sign(score) matches sign(forward_return)."""
    aligned = pd.concat([scores.rename("score"), returns.rename("return")], axis=1).dropna()
    aligned = aligned[aligned["score"] != 0]
    if aligned.empty:
        return float("nan")
    return float((np.sign(aligned["score"]) == np.sign(aligned["return"])).mean())


def quantile_summary(scores: pd.Series, returns: pd.Series, n_quantiles: int = 5) -> pd.DataFrame:
    """Mean forward return and hit rate by score quantile (1 = lowest score ... n = highest)."""
    aligned = pd.concat([scores.rename("score"), returns.rename("return")], axis=1).dropna()
    aligned["quantile"] = (
        pd.qcut(aligned["score"], n_quantiles, labels=False, duplicates="drop") + 1
    )
    grouped = aligned.groupby("quantile")["return"]
    summary = grouped.agg(mean_forward_return="mean", count="count")
    summary["hit_rate"] = grouped.apply(lambda s: (s > 0).mean())
    return summary


def rolling_ic(scores: pd.Series, returns: pd.Series, window: int) -> pd.Series:
    """Spearman IC over a trailing `window`-bar window (time stability). No lookahead."""
    aligned = pd.concat([scores.rename("score"), returns.rename("return")], axis=1)
    values = []
    for i in range(len(aligned)):
        if i + 1 < window:
            values.append(float("nan"))
            continue
        chunk = aligned.iloc[i + 1 - window : i + 1].dropna()
        values.append(information_coefficient(chunk["score"], chunk["return"]))
    return pd.Series(values, index=aligned.index, name="rolling_ic")


def ic_by_regime(scores: pd.Series, returns: pd.Series, regime: pd.Series) -> pd.Series:
    """IC computed separately within each distinct value of `regime` (e.g., high/low VIX)."""
    aligned = pd.concat(
        [scores.rename("score"), returns.rename("return"), regime.rename("regime")], axis=1
    ).dropna()
    return aligned.groupby("regime").apply(
        lambda g: information_coefficient(g["score"], g["return"])
    )


def split_holdout(df: pd.DataFrame, holdout_bars: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split off a trailing holdout slice (most recent `holdout_bars` rows).

    Screen signals only on the non-holdout portion; the holdout stays untouched
    until a signal survives initial screening (multiple-testing discipline).
    """
    if holdout_bars <= 0:
        return df, df.iloc[0:0]
    return df.iloc[:-holdout_bars], df.iloc[-holdout_bars:]


@dataclass(frozen=True)
class EvaluationResult:
    signal_name: str
    horizon_bars: int
    n_obs: int
    ic: float
    hit_rate: float
    quantile_summary: pd.DataFrame
    rolling_ic: pd.Series


def evaluate_signal(
    signal: Signal,
    features: pd.DataFrame,
    price_df: pd.DataFrame,
    n_quantiles: int = 5,
    rolling_window: int = 500,
) -> EvaluationResult:
    """Score a signal against realized forward returns and summarize its predictive power."""
    scores = signal.score(features)
    returns = forward_return(price_df, signal.horizon_bars)
    n_obs = len(pd.concat([scores.rename("s"), returns.rename("r")], axis=1).dropna())

    return EvaluationResult(
        signal_name=signal.name,
        horizon_bars=signal.horizon_bars,
        n_obs=n_obs,
        ic=information_coefficient(scores, returns),
        hit_rate=hit_rate(scores, returns),
        quantile_summary=quantile_summary(scores, returns, n_quantiles),
        rolling_ic=rolling_ic(scores, returns, rolling_window),
    )
