"""Simple vectorized, bar-based backtester.

A signal decided using data through bar t fills at bar t+1's open — never
same-bar. This module owns execution timing, cost accounting, and
performance metrics; position sizing from a score is a small, swappable step.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fsl.config import INTRADAY_BARS_PER_YEAR
from fsl.signals.base import Signal


def positions_from_scores(scores: pd.Series) -> pd.Series:
    """Simple sign-based position: +1 long, -1 short, 0 flat. NaN scores -> flat."""
    return np.sign(scores).fillna(0.0).rename("position")


def open_to_open_return(price_df: pd.DataFrame) -> pd.Series:
    """log(open_{t+1} / open_t) — realized return of a position entered at bar t's
    open and held to bar t+1's open.

    This is a P&L LABEL, forward-looking by construction (like
    evaluate.forward_return) — never a feature or signal input.
    """
    return np.log(price_df["open"].shift(-1) / price_df["open"]).rename("open_to_open_return")


@dataclass(frozen=True)
class BacktestResult:
    signal_name: str
    n_bars: int
    cost_points: float
    total_return: float
    sharpe: float
    max_drawdown: float
    turnover: float
    trade_count: int


def run_backtest(
    price_df: pd.DataFrame,
    signal: Signal,
    features: pd.DataFrame,
    cost_points: float = 0.0,
) -> BacktestResult:
    """Backtest `signal` on `price_df`, filling each decision at the NEXT bar's open.

    `cost_points` is charged per unit of position change (turnover), in price
    points, converted to return space via the fill price. Pass 0.0 for a
    gross (no-cost) run.
    """
    scores = signal.score(features)
    position = positions_from_scores(scores)
    executed_position = position.shift(1).fillna(0.0)

    open_return = open_to_open_return(price_df)
    gross_pnl = executed_position * open_return

    turnover_per_bar = executed_position.diff().fillna(0.0).abs()
    cost_per_bar = turnover_per_bar * cost_points / price_df["open"]

    net_pnl = (gross_pnl - cost_per_bar).dropna()
    turnover_per_bar = turnover_per_bar.reindex(net_pnl.index)

    equity_curve = net_pnl.cumsum()
    drawdown = equity_curve - equity_curve.cummax()

    mean_pnl = net_pnl.mean()
    std_pnl = net_pnl.std()
    sharpe = (
        float(mean_pnl / std_pnl * np.sqrt(INTRADAY_BARS_PER_YEAR))
        if std_pnl > 0
        else float("nan")
    )

    return BacktestResult(
        signal_name=signal.name,
        n_bars=len(net_pnl),
        cost_points=cost_points,
        total_return=float(net_pnl.sum()),
        sharpe=sharpe,
        max_drawdown=float(drawdown.min()) if len(drawdown) else float("nan"),
        turnover=float(turnover_per_bar.sum()),
        trade_count=int((turnover_per_bar > 0).sum()),
    )


def run_backtest_with_and_without_costs(
    price_df: pd.DataFrame,
    signal: Signal,
    features: pd.DataFrame,
    cost_points: float,
) -> dict[str, BacktestResult]:
    """Convenience: run the same backtest gross (no costs) and net (with costs)."""
    return {
        "gross": run_backtest(price_df, signal, features, cost_points=0.0),
        "net": run_backtest(price_df, signal, features, cost_points=cost_points),
    }
