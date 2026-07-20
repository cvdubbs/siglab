#!/usr/bin/env python3
"""CLI: pull/refresh bars from Yahoo Finance.

Primary symbols (ES=F, NQ=F) sync at 5-min interval; context symbols
(VIX, yields, dollar index) sync daily, since they're only used as
as-of-merged supplementary context, not traded directly.
"""

from __future__ import annotations

import argparse

from fsl.config import CONFIG, DAILY_BACKFILL_DAYS
from fsl.db.store import connect
from fsl.ingest.scheduler import sync_symbol
from fsl.ingest.yahoo import YahooDataSource


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=list(CONFIG.symbols),
        help="Primary intraday symbols to pull (default: configured ES/NQ symbols)",
    )
    parser.add_argument(
        "--context-symbols",
        nargs="+",
        default=list(CONFIG.context_symbols),
        help="Daily supplementary symbols to pull (default: configured VIX/TNX/DXY)",
    )
    parser.add_argument(
        "--skip-context", action="store_true", help="Skip the daily supplementary symbols"
    )
    args = parser.parse_args()

    CONFIG.db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = connect(CONFIG.db_path)
    source = YahooDataSource()
    try:
        for symbol in args.symbols:
            written = sync_symbol(conn, source, symbol)
            print(f"{symbol}: wrote {written} bars")

        if not args.skip_context:
            for symbol in args.context_symbols:
                written = sync_symbol(
                    conn,
                    source,
                    symbol,
                    interval=CONFIG.daily_interval,
                    backfill_days=DAILY_BACKFILL_DAYS,
                    chunk_days=DAILY_BACKFILL_DAYS,
                )
                print(f"{symbol} (daily): wrote {written} bars")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
