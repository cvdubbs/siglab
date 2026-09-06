#!/usr/bin/env python3
"""CLI: fit a Gaussian Markov-switching regime model on 5-min log returns
and forecast which regime is expected during the next RTH session's first
N hours (default 4h, i.e. 9:30-13:30 ET).

By default the model is fit only on the most recent `--lookback-days` of
bars (not full history) so the fitted regimes and current-state read are
close to the forecast target rather than diluted by months-old dynamics.
"""

from __future__ import annotations

import argparse

import pandas as pd

from fsl.config import CONFIG
from fsl.db.store import connect, query_bars
from fsl.features.context import next_rth_open
from fsl.features.price import bars_to_frame, log_return, restrict_to_recent
from fsl.features.regime import (
    current_regime_probabilities,
    default_regime_labels,
    fit_regime_model,
    forecast_regime_distribution,
    regime_summary,
    stationary_distribution,
    transition_matrix,
)

BAR_SECONDS = 300  # 5-min bars


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbols", nargs="+", default=list(CONFIG.symbols))
    parser.add_argument("--n-regimes", type=int, default=4)
    parser.add_argument("--window-hours", type=float, default=4.0)
    parser.add_argument(
        "--lookback-days",
        type=float,
        default=21.0,
        help="Fit only on bars within this many days of the latest bar (0 = use full history)",
    )
    args = parser.parse_args()

    conn = connect(CONFIG.db_path)
    try:
        for symbol in args.symbols:
            bars = query_bars(conn, symbol)
            if not bars:
                print(f"{symbol}: no bars stored, skipping. Run scripts/pull_data.py first.")
                continue
            run_symbol(symbol, bars, args.n_regimes, args.window_hours, args.lookback_days)
    finally:
        conn.close()


def run_symbol(
    symbol: str, bars, n_regimes: int, window_hours: float, lookback_days: float
) -> None:
    price_df = bars_to_frame(bars)
    if lookback_days > 0:
        price_df = restrict_to_recent(price_df, lookback_days)
    returns = log_return(price_df, periods=1)
    labels = default_regime_labels(n_regimes)

    window_desc = f"last {lookback_days:g}d" if lookback_days > 0 else "full history"
    print("=" * 72)
    print(
        f"{symbol}  ({len(returns.dropna())} 5-min log returns, {window_desc}: "
        f"{pd.Timestamp(returns.index[0], unit='s', tz='UTC').date()} -> "
        f"{pd.Timestamp(returns.index[-1], unit='s', tz='UTC').date()})"
    )
    print("=" * 72)

    model = fit_regime_model(returns, n_regimes=n_regimes)
    summary = regime_summary(model).rename(index=labels)
    print()
    print("Regime summary (per-5-min-bar log return stats, empirical by fitted regime):")
    print(summary.to_string(float_format=lambda x: f"{x:.6f}"))

    transition = transition_matrix(model)
    current = current_regime_probabilities(model)
    stationary = stationary_distribution(transition)

    last_ts = returns.dropna().index[-1]
    last_time = pd.Timestamp(last_ts, unit="s", tz="UTC")
    window_start = next_rth_open(last_time)
    window_end = window_start + pd.Timedelta(hours=window_hours)

    steps_to_start = round((window_start - last_time).total_seconds() / BAR_SECONDS)
    steps_to_end = round((window_end - last_time).total_seconds() / BAR_SECONDS)

    print()
    print(f"Last observation: {last_time} ({last_time.tz_convert('America/New_York')} ET)")
    print(
        f"Next RTH session first {window_hours:g}h: "
        f"{window_start.tz_convert('America/New_York')} -> {window_end.tz_convert('America/New_York')} ET"
    )
    print(f"({steps_to_start} bars ahead to window start, {steps_to_end} bars ahead to window end)")

    probs_at_start = forecast_regime_distribution(transition, current, steps_to_start)
    probs_at_end = forecast_regime_distribution(transition, current, steps_to_end)
    window_avg = sum(
        forecast_regime_distribution(transition, current, s)
        for s in range(steps_to_start, steps_to_end + 1)
    ) / (steps_to_end - steps_to_start + 1)

    print()
    print("Current smoothed regime probabilities (as of last observation):")
    for i in range(n_regimes):
        print(f"  {labels[i]:10s}  {current[i]:.3f}")

    print()
    print("Forecast regime probabilities:")
    for i in range(n_regimes):
        print(
            f"  {labels[i]:10s}  at window start: {probs_at_start[i]:.3f}   "
            f"at window end: {probs_at_end[i]:.3f}   "
            f"avg across window: {window_avg[i]:.3f}   "
            f"long-run base rate: {stationary[i]:.3f}"
        )
    print()


if __name__ == "__main__":
    main()
