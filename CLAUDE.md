# Futures Signal Lab

Project guide for Claude Code. Read this fully before making changes.

## Project Overview

A Python research platform for discovering and testing predictive signals on US equity index futures:

- **ES** — S&P 500 E-mini futures (`ES=F` on Yahoo Finance)
- **NQ** — Nasdaq 100 E-mini futures (`NQ=F` on Yahoo Finance)

The system has three layers:

1. **Data layer** — pull 5-minute interval market data from external APIs and persist it in SQLite
2. **Feature layer** — compute derived features (returns, volatility, volume profiles, cross-asset context, fundamentals/macro where relevant)
3. **Signal research layer** — define candidate signals, evaluate their predictive power, and backtest them with honest, leak-free methodology

This is a research tool, not a live trading system. No order execution code.

## Tech Stack

- **Python 3.11+**
- **SQLite** via the stdlib `sqlite3` module (no ORM unless complexity demands it; if so, prefer SQLAlchemy Core over the ORM)
- **requests** for raw HTTP pulls; **yfinance** is acceptable as a convenience wrapper for Yahoo Finance
- **pandas / numpy** for data manipulation
- **scipy / statsmodels** for statistical testing
- **matplotlib** for research plots
- **pytest** for tests

Keep dependencies minimal. Ask before adding anything heavyweight (no sklearn/torch until the signal framework justifies it).

## Repository Structure

```
futures-signal-lab/
├── CLAUDE.md
├── README.md
├── pyproject.toml
├── data/
│   └── market.db            # SQLite DB (gitignored)
├── src/
│   └── fsl/
│       ├── __init__.py
│       ├── config.py        # symbols, intervals, DB path, API settings
│       ├── db/
│       │   ├── schema.py    # table definitions + migrations
│       │   └── store.py     # read/write helpers (upsert bars, query ranges)
│       ├── ingest/
│       │   ├── yahoo.py     # Yahoo Finance 5-min bar puller
│       │   ├── base.py      # abstract DataSource interface
│       │   └── scheduler.py # incremental update logic (pull only what's missing)
│       ├── features/
│       │   ├── price.py     # returns, ranges, gaps, VWAP distance
│       │   ├── volume.py    # relative volume, volume profile features
│       │   └── context.py   # time-of-day, session flags, cross-asset (ES vs NQ)
│       └── signals/
│           ├── base.py      # Signal interface: fit-free transform -> series of scores
│           ├── registry.py  # register/discover signals by name
│           ├── evaluate.py  # IC, hit rate, forward-return analysis
│           └── backtest.py  # simple vectorized backtester with costs
├── scripts/
│   ├── init_db.py
│   ├── pull_data.py         # CLI: pull/refresh bars
│   └── run_eval.py          # CLI: evaluate a signal by name
└── tests/
```

## Data Layer

### Schema (starting point)

```sql
CREATE TABLE IF NOT EXISTS bars (
    symbol      TEXT NOT NULL,          -- 'ES=F', 'NQ=F'
    ts          INTEGER NOT NULL,       -- UTC epoch seconds, bar open time
    open        REAL NOT NULL,
    high        REAL NOT NULL,
    low         REAL NOT NULL,
    close       REAL NOT NULL,
    volume      REAL,
    source      TEXT NOT NULL DEFAULT 'yahoo',
    ingested_at INTEGER NOT NULL,
    PRIMARY KEY (symbol, ts, source)
);

CREATE TABLE IF NOT EXISTS ingest_log (
    id          INTEGER PRIMARY KEY,
    symbol      TEXT NOT NULL,
    start_ts    INTEGER,
    end_ts      INTEGER,
    rows        INTEGER,
    source      TEXT,
    ran_at      INTEGER NOT NULL,
    status      TEXT                    -- 'ok' | 'partial' | 'error'
);
```

Rules:
- All timestamps stored as **UTC epoch seconds**. Convert to US/Eastern only at the display/feature layer (session logic cares about ET).
- Ingestion is **idempotent**: use `INSERT OR REPLACE` / upsert keyed on `(symbol, ts, source)`. Re-running a pull must never duplicate rows.
- Never mutate historical bars silently. If a source revises data, the upsert handles it, and the `ingest_log` records the pull.
- The `source` column exists so we can add providers later (e.g., a proper futures data vendor) without schema changes.

### Yahoo Finance constraints (important)

- Yahoo only serves **~60 days of 5-minute history**, and intraday requests are capped per call. The scheduler must:
  - On first run, backfill the full available window in chunks.
  - On subsequent runs, pull only from the last stored `ts` forward.
- Yahoo intraday data for futures is delayed and occasionally has gaps/bad prints. Add a validation pass: flag bars with zero/negative prices, high < low, or absurd single-bar returns. Store flags, don't delete rows.
- Because history is short from Yahoo, design the ingest layer so daily-interval data can supplement 5-min data for longer-horizon features, and so another provider can slot in behind the `DataSource` interface later.

### Supplementary data (roadmap, same patterns apply)

- **VIX** (`^VIX`) — volatility context
- **Treasury yields** (`^TNX`) — rate context
- **Dollar index** (`DX-Y.NYB`)
- Daily fundamentals/macro series as available (these will be daily-frequency; features must forward-fill them onto the 5-min grid **as-of**, never with lookahead)

## Feature Layer Rules

- Every feature is a pure function: `DataFrame in -> Series/DataFrame out`. No hidden state, no DB access inside feature functions.
- **No lookahead, ever.** A feature value at bar `t` may only use data with timestamps `<= t`'s bar open (or close, if explicitly documented). Daily data merged onto intraday bars must use `merge_asof` semantics.
- Handle futures sessions correctly: ES/NQ trade nearly 23 hours. Include session features (RTH vs overnight, minutes since RTH open, day of week) rather than assuming a 9:30–4:00 world.

## Signal Research Framework

- A **Signal** takes the feature frame and produces a score series (higher = more bullish over some defined forward horizon). Each signal declares its horizon (e.g., next 1 bar, next 12 bars = 1 hour).
- **Evaluation** (`evaluate.py`) reports for each signal:
  - Information coefficient (Spearman rank corr of score vs forward return)
  - Hit rate and average forward return by score quantile
  - Stability across time (rolling IC) and across regimes (high/low VIX)
- **Backtesting** (`backtest.py`):
  - Vectorized, bar-based, signal at bar `t` fills at bar `t+1` open — never same-bar fills
  - Include per-trade cost assumptions (spread + commission, configurable in `config.py`); report results with and without costs
  - Report Sharpe, max drawdown, turnover, and trade count
- **Multiple-testing discipline**: log every signal ever evaluated in the DB or a results file. When many signals are tried, the best one's in-sample stats are inflated — keep a held-out recent period untouched until a signal survives initial screening.

## Coding Conventions

- Type hints everywhere; run `ruff` for lint/format.
- Small, testable functions. Ingest, features, and evaluation must each be runnable and testable in isolation.
- Config in `config.py` (symbols, DB path, cost assumptions) — no magic constants scattered in modules.
- Every module that touches money-relevant math gets a pytest test with a hand-computed expected value.
- CLI scripts in `scripts/` are thin wrappers around `src/fsl/` functions.

## Build Order

1. `config.py`, `db/schema.py`, `db/store.py`, `scripts/init_db.py` — get the DB standing with tests
2. `ingest/yahoo.py` + `scripts/pull_data.py` — backfill and incremental 5-min pulls for ES=F and NQ=F, with the validation pass
3. `features/price.py` and `features/context.py` — first feature set
4. `signals/base.py`, `evaluate.py` — evaluate one deliberately simple baseline signal (e.g., prior-bar return) end to end to prove the pipeline
5. `backtest.py` with costs
6. Supplementary data (VIX, yields) and `features/volume.py`
7. Only then: expand the signal library

## Things NOT To Do

- No live trading / order routing code
- No scraping Yahoo pages — use their chart API endpoints or yfinance
- No lookahead bias, no same-bar fills, no survivorship shortcuts
- Don't silently drop bad data; flag it
- Don't add ML models before the statistical evaluation framework is solid
