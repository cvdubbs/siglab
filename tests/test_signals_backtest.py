from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fsl.config import INTRADAY_BARS_PER_YEAR
from fsl.signals.backtest import (
    BacktestResult,
    open_to_open_return,
    positions_from_scores,
    run_backtest,
)
from fsl.signals.base import Signal


class FixedScoreSignal(Signal):
    """Test double: returns a caller-supplied score series, ignoring `features`."""

    def __init__(self, scores: pd.Series, horizon_bars: int = 1):
        super().__init__(name="fixed", horizon_bars=horizon_bars)
        self._scores = scores

    def score(self, features: pd.DataFrame) -> pd.Series:
        return self._scores.reindex(features.index)


def make_price_frame(opens: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "open": opens,
            "high": [o + 1 for o in opens],
            "low": [o - 1 for o in opens],
            "close": opens,
            "volume": [10.0] * len(opens),
        },
        index=pd.Index([i * 300 for i in range(len(opens))], name="ts"),
    )


# --- positions_from_scores -----------------------------------------------------


def test_positions_from_scores_sign_and_nan_handling():
    scores = pd.Series([2.0, -3.0, 0.0, np.nan])
    result = positions_from_scores(scores)
    assert list(result) == [1.0, -1.0, 0.0, 0.0]


# --- open_to_open_return ---------------------------------------------------------


def test_open_to_open_return_hand_computed():
    df = make_price_frame([100.0, 102.0, 101.0, 105.0])
    result = open_to_open_return(df)
    assert result.iloc[0] == pytest.approx(np.log(102.0 / 100.0))
    assert result.iloc[1] == pytest.approx(np.log(101.0 / 102.0))
    assert result.iloc[2] == pytest.approx(np.log(105.0 / 101.0))
    assert result.iloc[3] != result.iloc[3]  # NaN, no next bar


# --- run_backtest: hand-computed 4-bar scenario -----------------------------------


def _scenario():
    opens = [100.0, 102.0, 101.0, 105.0]
    df = make_price_frame(opens)
    scores = pd.Series([1.0, -1.0, 1.0, np.nan], index=df.index)
    signal = FixedScoreSignal(scores)
    return df, signal


def test_run_backtest_gross_hand_computed():
    df, signal = _scenario()
    result = run_backtest(df, signal, df, cost_points=0.0)

    r1 = np.log(101.0 / 102.0)  # position +1 held over bar 1's open->open
    r2 = -np.log(105.0 / 101.0)  # position -1 held over bar 2's open->open
    expected_total = 0.0 + r1 + r2

    assert isinstance(result, BacktestResult)
    assert result.n_bars == 3  # last bar dropped: no next-bar open to realize pnl
    assert result.total_return == pytest.approx(expected_total)
    assert result.turnover == pytest.approx(3.0)  # |0-0| + |1-0| + |-1-1| = 0+1+2
    assert result.trade_count == 2  # bars 1 and 2 changed position


def test_run_backtest_costs_reduce_return_and_scale_with_fill_price():
    df, signal = _scenario()
    gross = run_backtest(df, signal, df, cost_points=0.0)
    net = run_backtest(df, signal, df, cost_points=1.0)

    expected_cost_bar1 = 1.0 * 1.0 / 102.0  # turnover=1 at bar1, fill price = open[1]
    expected_cost_bar2 = 2.0 * 1.0 / 101.0  # turnover=2 at bar2, fill price = open[2]
    expected_net_total = gross.total_return - expected_cost_bar1 - expected_cost_bar2

    assert net.total_return < gross.total_return
    assert net.total_return == pytest.approx(expected_net_total)
    assert net.turnover == pytest.approx(gross.turnover)  # costs don't change trade sizing
    assert net.trade_count == gross.trade_count


def test_run_backtest_max_drawdown_matches_monotonic_equity_curve():
    df, signal = _scenario()
    result = run_backtest(df, signal, df, cost_points=0.0)
    # pnl is [0, r1<0, r2<0] -> equity curve is non-increasing after bar 0,
    # so max drawdown equals the total return.
    assert result.max_drawdown == pytest.approx(result.total_return)


def test_run_backtest_sharpe_cross_check():
    df, signal = _scenario()
    result = run_backtest(df, signal, df, cost_points=0.0)

    r1 = np.log(101.0 / 102.0)
    r2 = -np.log(105.0 / 101.0)
    pnl = pd.Series([0.0, r1, r2])
    expected_sharpe = pnl.mean() / pnl.std() * np.sqrt(INTRADAY_BARS_PER_YEAR)

    assert result.sharpe == pytest.approx(expected_sharpe)


def test_run_backtest_late_score_change_has_no_realized_effect():
    # The score decided at the second-to-last bar only sets the position for the
    # final bar, whose pnl is dropped (no next-bar open to realize it against).
    # Changing it must not move any already-realized bar's pnl — this is what
    # actually guarantees "signal at t fills at t+1, never same-bar or earlier".
    df, _ = _scenario()
    scores_a = pd.Series([1.0, -1.0, 1.0, np.nan], index=df.index)
    scores_b = scores_a.copy()
    scores_b.iloc[2] = -5.0

    result_a = run_backtest(df, FixedScoreSignal(scores_a), df, cost_points=0.0)
    result_b = run_backtest(df, FixedScoreSignal(scores_b), df, cost_points=0.0)

    assert result_a.total_return == pytest.approx(result_b.total_return)
    assert result_a.n_bars == result_b.n_bars
