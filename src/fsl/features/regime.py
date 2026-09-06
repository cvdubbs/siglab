"""Gaussian Markov-switching (HMM-style) regime model for a return series.

Fits a `statsmodels` MarkovRegression with regime-dependent mean and
variance — a hidden state that flips between (e.g.) a calm and a turbulent
return distribution. Regimes are always labeled by ascending volatility
(0 = lowest-vol ... k-1 = highest-vol) so results are comparable across
symbols/fits regardless of which internal state index the optimizer happened
to land on.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

from fsl.config import INTRADAY_BARS_PER_YEAR


@dataclass(frozen=True)
class RegimeModel:
    result: object  # statsmodels MarkovRegressionResultsWrapper
    returns: pd.Series  # series the model was fit on (NaN-dropped), aligned to result's probabilities
    regime_order: list[int]  # fitted-state index, sorted ascending by volatility


def fit_regime_model(returns: pd.Series, n_regimes: int = 2) -> RegimeModel:
    """Fit a Gaussian regime-switching model with regime-dependent mean and variance.

    Uses more EM iterations and multiple random restarts than the statsmodels
    default (which reliably fails to converge on data this size) — verified
    against a converged fit that this changes nothing but the warning.
    """
    clean = returns.dropna()
    # Fit on a plain array: our `ts` index isn't a statsmodels-recognized date/period
    # index, and we only ever align results back to `clean.index` positionally. This
    # also means `result.params` comes back as a bare ndarray, not name-indexed.
    model = MarkovRegression(clean.to_numpy(), k_regimes=n_regimes, trend="c", switching_variance=True)
    result = model.fit(maxiter=1000, em_iter=20, search_reps=20)
    sigma2_idx = [model.param_names.index(f"sigma2[{i}]") for i in range(n_regimes)]
    sigma2 = np.asarray(result.params)[sigma2_idx]
    regime_order = list(np.argsort(sigma2))
    return RegimeModel(result=result, returns=clean, regime_order=regime_order)


def assign_regimes(model: RegimeModel) -> pd.Series:
    """Most-likely regime label (0=lowest-vol ... k-1=highest-vol) per observation."""
    smoothed = np.asarray(model.result.smoothed_marginal_probabilities)
    fitted_state = smoothed.argmax(axis=1)
    remap = {fitted: label for label, fitted in enumerate(model.regime_order)}
    labels = np.vectorize(remap.get)(fitted_state)
    return pd.Series(labels, index=model.returns.index, name="regime")


def summarize_by_regime(
    returns: pd.Series, regimes: pd.Series, bars_per_year: int = INTRADAY_BARS_PER_YEAR
) -> pd.DataFrame:
    """Empirical mean/median/std (per-bar) and annualized vol for each regime label."""
    grouped = returns.groupby(regimes)
    summary = grouped.agg(mean="mean", median="median", std="std", n_obs="count")
    summary["vol_annualized"] = summary["std"] * np.sqrt(bars_per_year)
    summary.index.name = "regime"
    return summary


def regime_summary(model: RegimeModel, bars_per_year: int = INTRADAY_BARS_PER_YEAR) -> pd.DataFrame:
    """Per-regime mean/median/std/annualized-vol, from bars empirically assigned to each regime."""
    return summarize_by_regime(model.returns, assign_regimes(model), bars_per_year=bars_per_year)


def transition_matrix(model: RegimeModel) -> np.ndarray:
    """Column-stochastic transition matrix M, in low-vol..high-vol label order.

    M[i, j] = P(regime_t = i | regime_{t-1} = j).
    """
    raw = np.asarray(model.result.regime_transition)[:, :, 0]  # fitted-state indexed
    order = model.regime_order
    return raw[np.ix_(order, order)]


def current_regime_probabilities(model: RegimeModel) -> np.ndarray:
    """Smoothed probability of each regime (low-vol..high-vol order) at the last observation."""
    smoothed_last = np.asarray(model.result.smoothed_marginal_probabilities)[-1]
    return smoothed_last[model.regime_order]


def forecast_regime_distribution(transition: np.ndarray, current: np.ndarray, steps_ahead: int) -> np.ndarray:
    """Probability distribution over regimes `steps_ahead` bars beyond `current`.

    `transition` must be column-stochastic (see `transition_matrix`); `current`
    is a probability vector in the same regime-label order.
    """
    if steps_ahead <= 0:
        return np.asarray(current)
    return np.linalg.matrix_power(transition, steps_ahead) @ current


def stationary_distribution(transition: np.ndarray) -> np.ndarray:
    """Long-run (unconditional) regime probabilities implied by the transition matrix."""
    eigenvalues, eigenvectors = np.linalg.eig(transition)
    idx = np.argmin(np.abs(eigenvalues - 1.0))
    vec = np.real(eigenvectors[:, idx])
    return vec / vec.sum()


_REGIME_LABEL_SETS: dict[int, list[str]] = {
    1: ["flat"],
    2: ["low-vol", "high-vol"],
    3: ["low-vol", "medium-vol", "high-vol"],
    4: ["quiet", "calm", "active", "turbulent"],
}


def default_regime_labels(n_regimes: int) -> dict[int, str]:
    """Human-friendly ascending-volatility labels (0=lowest-vol...) for a regime count."""
    names = _REGIME_LABEL_SETS.get(n_regimes) or [f"regime-{i}" for i in range(n_regimes)]
    return dict(enumerate(names))
