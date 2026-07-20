from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fsl.features.price import log_return
from fsl.signals import registry
from fsl.signals.base import Signal
from fsl.signals.evaluate import (
    EvaluationResult,
    evaluate_signal,
    forward_return,
    hit_rate,
    information_coefficient,
    quantile_summary,
    rolling_ic,
    split_holdout,
)


def make_price_frame(closes: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "open": closes,
            "high": [c + 1 for c in closes],
            "low": [c - 1 for c in closes],
            "close": closes,
            "volume": [10.0] * len(closes),
        },
        index=pd.Index([i * 300 for i in range(len(closes))], name="ts"),
    )


# --- base.py -----------------------------------------------------------------


class ConstantSignal(Signal):
    def __init__(self, value: float = 1.0, horizon_bars: int = 1):
        super().__init__(name="constant", horizon_bars=horizon_bars)
        self._value = value

    def score(self, features: pd.DataFrame) -> pd.Series:
        return pd.Series(self._value, index=features.index, name="score")


def test_signal_stores_name_and_horizon():
    signal = ConstantSignal(value=2.0, horizon_bars=12)
    assert signal.name == "constant"
    assert signal.horizon_bars == 12


def test_signal_score_is_pure_transform():
    signal = ConstantSignal(value=3.0)
    df = make_price_frame([100.0, 101.0, 102.0])
    scores = signal.score(df)
    assert list(scores) == [3.0, 3.0, 3.0]
    assert list(scores.index) == list(df.index)


# --- registry.py ---------------------------------------------------------------


def test_prior_bar_return_is_registered_and_matches_log_return():
    signal = registry.get("prior_bar_return")
    df = make_price_frame([100.0, 110.0, 121.0])
    pd.testing.assert_series_equal(
        signal.score(df), log_return(df, periods=1), check_names=False
    )


def test_registry_get_unknown_name_raises():
    with pytest.raises(KeyError):
        registry.get("does_not_exist")


def test_registry_all_names_includes_baseline():
    assert "prior_bar_return" in registry.all_names()


# --- evaluate.py: forward_return -----------------------------------------------


def test_forward_return_hand_computed():
    df = make_price_frame([100.0, 110.0, 121.0])
    result = forward_return(df, horizon_bars=1)
    assert result.iloc[0] == pytest.approx(np.log(1.1))
    assert result.iloc[1] == pytest.approx(np.log(1.1))
    assert result.iloc[2] != result.iloc[2]  # NaN, no future bar


# --- evaluate.py: information_coefficient --------------------------------------


def test_ic_perfect_positive_rank_correlation():
    scores = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    returns = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0])
    assert information_coefficient(scores, returns) == pytest.approx(1.0)


def test_ic_perfect_negative_rank_correlation():
    scores = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    returns = pd.Series([50.0, 40.0, 30.0, 20.0, 10.0])
    assert information_coefficient(scores, returns) == pytest.approx(-1.0)


def test_ic_ignores_nan_rows():
    scores = pd.Series([1.0, 2.0, np.nan, 4.0])
    returns = pd.Series([10.0, 20.0, 30.0, 40.0])
    assert information_coefficient(scores, returns) == pytest.approx(1.0)


# --- evaluate.py: hit_rate ------------------------------------------------------


def test_hit_rate_hand_computed():
    scores = pd.Series([1.0, -1.0, 2.0, -2.0])
    returns = pd.Series([0.5, -0.3, -0.1, 0.2])
    # matches: (+,+) yes, (-,-) yes, (+,-) no, (-,+) no -> 2/4
    assert hit_rate(scores, returns) == pytest.approx(0.5)


# --- evaluate.py: quantile_summary ----------------------------------------------


def test_quantile_summary_hand_computed():
    scores = pd.Series([1.0, 2.0, 3.0, 4.0])
    returns = pd.Series([0.1, 0.2, -0.1, 0.4])
    summary = quantile_summary(scores, returns, n_quantiles=2)

    assert summary.loc[1, "mean_forward_return"] == pytest.approx(0.15)  # (0.1+0.2)/2
    assert summary.loc[1, "hit_rate"] == pytest.approx(1.0)
    assert summary.loc[2, "mean_forward_return"] == pytest.approx(0.15)  # (-0.1+0.4)/2
    assert summary.loc[2, "hit_rate"] == pytest.approx(0.5)
    assert summary.loc[1, "count"] == 2
    assert summary.loc[2, "count"] == 2


# --- evaluate.py: rolling_ic -----------------------------------------------------


def test_rolling_ic_no_lookahead():
    scores = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
    returns_a = pd.Series([10.0, 20.0, 30.0, 40.0, 50.0])
    returns_b = returns_a.copy()
    returns_b.iloc[4] = -9999.0  # perturb only the final (future-most) row

    ic_a = rolling_ic(scores, returns_a, window=3)
    ic_b = rolling_ic(scores, returns_b, window=3)

    assert ic_a.iloc[:4].equals(ic_b.iloc[:4])  # earlier windows unaffected
    assert ic_a.iloc[4] != ic_b.iloc[4]  # only the window that includes row 4 changes


def test_rolling_ic_nan_before_window_full():
    scores = pd.Series([1.0, 2.0, 3.0])
    returns = pd.Series([1.0, 2.0, 3.0])
    result = rolling_ic(scores, returns, window=3)
    assert result.iloc[0] != result.iloc[0]
    assert result.iloc[1] != result.iloc[1]
    assert result.iloc[2] == pytest.approx(1.0)


# --- evaluate.py: split_holdout ---------------------------------------------------


def test_split_holdout_hand_computed():
    df = make_price_frame([float(i) for i in range(10)])
    train, holdout = split_holdout(df, holdout_bars=3)
    assert len(train) == 7
    assert len(holdout) == 3
    assert train.index[-1] < holdout.index[0]


def test_split_holdout_zero_reserves_nothing():
    df = make_price_frame([1.0, 2.0, 3.0])
    train, holdout = split_holdout(df, holdout_bars=0)
    assert len(train) == 3
    assert len(holdout) == 0


# --- evaluate.py: evaluate_signal (integration) -----------------------------------


def test_evaluate_signal_end_to_end():
    closes = [100.0 + i * 0.1 for i in range(50)]
    df = make_price_frame(closes)
    signal = registry.get("prior_bar_return")

    result = evaluate_signal(signal, df, df, n_quantiles=5, rolling_window=10)

    assert isinstance(result, EvaluationResult)
    assert result.signal_name == "prior_bar_return"
    assert result.horizon_bars == 1
    assert result.n_obs > 0
    assert -1.0 <= result.ic <= 1.0
    assert 0.0 <= result.hit_rate <= 1.0
    assert len(result.quantile_summary) <= 5
    assert len(result.rolling_ic) == len(df)
