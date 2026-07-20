#!/usr/bin/env python3
"""CLI: evaluate a registered signal by name against DB-stored bars."""

from __future__ import annotations

import argparse

from fsl.config import CONFIG
from fsl.db.store import connect, query_bars
from fsl.features.price import bars_to_frame
from fsl.signals import registry
from fsl.signals.backtest import run_backtest_with_and_without_costs
from fsl.signals.evaluate import evaluate_signal, split_holdout


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--symbol", default=CONFIG.symbols[0])
    parser.add_argument("--signal", default="prior_bar_return", choices=registry.all_names())
    parser.add_argument("--quantiles", type=int, default=5)
    parser.add_argument("--rolling-window", type=int, default=500)
    parser.add_argument(
        "--holdout-bars",
        type=int,
        default=576,  # ~2 trading days of 5-min bars, reserved and left untouched
        help="Most recent bars reserved as an untouched holdout (multiple-testing discipline)",
    )
    parser.add_argument(
        "--backtest",
        action="store_true",
        help="Also run a vectorized backtest (gross vs net of costs) for this signal/symbol",
    )
    args = parser.parse_args()

    conn = connect(CONFIG.db_path)
    try:
        bars = query_bars(conn, args.symbol)
    finally:
        conn.close()
    if not bars:
        raise SystemExit(f"No bars stored for {args.symbol}. Run scripts/pull_data.py first.")

    price_df = bars_to_frame(bars)
    train_df, holdout_df = split_holdout(price_df, args.holdout_bars)

    signal = registry.get(args.signal)
    result = evaluate_signal(
        signal, train_df, train_df, n_quantiles=args.quantiles, rolling_window=args.rolling_window
    )

    print(f"Signal: {result.signal_name}  horizon={result.horizon_bars} bars  n={result.n_obs}")
    print(f"Held out (untouched): {len(holdout_df)} most recent bars")
    print(f"IC (Spearman): {result.ic:.4f}")
    print(f"Hit rate:      {result.hit_rate:.4f}")
    print()
    print("Forward return by score quantile:")
    print(result.quantile_summary.to_string())
    print()
    print("Rolling IC (stability):")
    print(result.rolling_ic.describe().to_string())

    if args.backtest:
        cost_points = CONFIG.cost_assumptions[args.symbol].total_points
        backtests = run_backtest_with_and_without_costs(
            train_df, signal, train_df, cost_points=cost_points
        )
        print()
        print(f"Backtest (cost = {cost_points} points/trade):")
        for label, bt in backtests.items():
            print(
                f"  {label:5s}  n={bt.n_bars:6d}  total_return={bt.total_return:+.5f}  "
                f"sharpe={bt.sharpe:+.2f}  max_dd={bt.max_drawdown:+.5f}  "
                f"turnover={bt.turnover:.1f}  trades={bt.trade_count}"
            )


if __name__ == "__main__":
    main()
