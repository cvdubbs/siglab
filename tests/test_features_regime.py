from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fsl.features.regime import (
    default_regime_labels,
    fit_regime_model,
    forecast_regime_distribution,
    regime_summary,
    stationary_distribution,
    summarize_by_regime,
)


# --- summarize_by_regime: hand-computed --------------------------------------------


def test_summarize_by_regime_hand_computed():
    returns = pd.Series([0.01, 0.02, -0.10, 0.30, 0.03])
    regimes = pd.Series([0, 0, 1, 1, 0])

    summary = summarize_by_regime(returns, regimes, bars_per_year=100)

    assert summary.loc[0, "mean"] == pytest.approx((0.01 + 0.02 + 0.03) / 3)
    assert summary.loc[0, "median"] == pytest.approx(0.02)
    assert summary.loc[0, "n_obs"] == 3
    assert summary.loc[1, "mean"] == pytest.approx((-0.10 + 0.30) / 2)
    assert summary.loc[1, "median"] == pytest.approx(0.10)
    assert summary.loc[1, "n_obs"] == 2

    expected_std_0 = pd.Series([0.01, 0.02, 0.03]).std()
    assert summary.loc[0, "std"] == pytest.approx(expected_std_0)
    assert summary.loc[0, "vol_annualized"] == pytest.approx(expected_std_0 * np.sqrt(100))


# --- forecast_regime_distribution / stationary_distribution: hand-computed ----------


def test_forecast_regime_distribution_zero_steps_returns_current():
    transition = np.array([[0.9, 0.2], [0.1, 0.8]])
    current = np.array([0.3, 0.7])
    result = forecast_regime_distribution(transition, current, steps_ahead=0)
    np.testing.assert_allclose(result, current)


def test_forecast_regime_distribution_one_step_hand_computed():
    transition = np.array([[0.9, 0.2], [0.1, 0.8]])  # column-stochastic
    current = np.array([1.0, 0.0])  # certain to be in regime 0 now
    result = forecast_regime_distribution(transition, current, steps_ahead=1)
    # P(regime_1 = 0) = M[0,0]*1 + M[0,1]*0 = 0.9
    np.testing.assert_allclose(result, [0.9, 0.1])


def test_forecast_regime_distribution_matches_repeated_multiplication():
    transition = np.array([[0.95, 0.1], [0.05, 0.9]])
    current = np.array([0.4, 0.6])

    v = current.copy()
    for _ in range(5):
        v = transition @ v

    result = forecast_regime_distribution(transition, current, steps_ahead=5)
    np.testing.assert_allclose(result, v)


def test_forecast_regime_distribution_probabilities_sum_to_one():
    transition = np.array([[0.7, 0.3], [0.3, 0.7]])
    current = np.array([0.5, 0.5])
    for steps in (1, 10, 100):
        result = forecast_regime_distribution(transition, current, steps_ahead=steps)
        assert result.sum() == pytest.approx(1.0)


def test_stationary_distribution_hand_computed():
    # Symmetric 2-state chain -> stationary distribution is uniform regardless of p.
    transition = np.array([[0.8, 0.2], [0.2, 0.8]])
    result = stationary_distribution(transition)
    np.testing.assert_allclose(result, [0.5, 0.5], atol=1e-8)


def test_stationary_distribution_is_a_fixed_point():
    transition = np.array([[0.95, 0.1], [0.05, 0.9]])
    result = stationary_distribution(transition)
    np.testing.assert_allclose(transition @ result, result, atol=1e-8)
    assert result.sum() == pytest.approx(1.0)


# --- fit_regime_model: synthetic recovery (integration) -----------------------------


def test_fit_regime_model_recovers_two_well_separated_regimes():
    rng = np.random.default_rng(0)
    calm = rng.normal(0.0002, 0.001, 300)
    turbulent = rng.normal(-0.0005, 0.006, 300)
    returns = pd.Series(np.concatenate([calm, turbulent, calm, turbulent]))

    model = fit_regime_model(returns, n_regimes=2)
    summary = regime_summary(model)

    assert list(summary.index) == [0, 1]  # 0 = low-vol, 1 = high-vol by construction
    assert summary.loc[0, "std"] < summary.loc[1, "std"]
    # recovered stats should be in the ballpark of the true generating parameters
    assert summary.loc[0, "std"] == pytest.approx(0.001, rel=0.5)
    assert summary.loc[1, "std"] == pytest.approx(0.006, rel=0.5)
    assert summary.loc[0, "n_obs"] + summary.loc[1, "n_obs"] == len(returns)


# --- default_regime_labels ----------------------------------------------------------


def test_default_regime_labels_two():
    assert default_regime_labels(2) == {0: "low-vol", 1: "high-vol"}


def test_default_regime_labels_four():
    assert default_regime_labels(4) == {
        0: "quiet",
        1: "calm",
        2: "active",
        3: "turbulent",
    }


def test_default_regime_labels_falls_back_for_unlisted_count():
    result = default_regime_labels(5)
    assert result == {0: "regime-0", 1: "regime-1", 2: "regime-2", 3: "regime-3", 4: "regime-4"}
