"""Central configuration: symbols, intervals, DB path, cost assumptions.

No magic constants elsewhere — modules import from here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DB_PATH = REPO_ROOT / "data" / "market.db"

# Primary tradeable symbols (Yahoo Finance tickers).
SYMBOLS: tuple[str, ...] = ("ES=F", "NQ=F")

# Supplementary context symbols (roadmap: VIX, yields, dollar index).
CONTEXT_SYMBOLS: tuple[str, ...] = ("^VIX", "^TNX", "DX-Y.NYB")

INTRADAY_INTERVAL = "5m"
DAILY_INTERVAL = "1d"

# Yahoo Finance caps intraday history to ~60 days and limits rows per request.
YAHOO_INTRADAY_MAX_DAYS = 60
YAHOO_INTRADAY_CHUNK_DAYS = 7

DEFAULT_SOURCE = "yahoo"

# A single 5-min bar moving more than this fraction is flagged as a bad print.
VALIDATION_MAX_ABS_RETURN = 0.10

# Sharpe annualization factor for 5-min bars: ~23h/day session, 252 trading days/year.
INTRADAY_BARS_PER_YEAR = 252 * (23 * 60 // 5)

# Backfill window for daily-frequency supplementary series (VIX, yields, dollar
# index). Unlike intraday, Yahoo doesn't cap daily history to ~60 days, so this
# can be generous without needing to chunk requests.
DAILY_BACKFILL_DAYS = 1825  # ~5 years


@dataclass(frozen=True)
class CostAssumptions:
    """Per-trade cost assumptions used by the backtester, in price points."""

    spread_points: float
    commission_points: float

    @property
    def total_points(self) -> float:
        return self.spread_points + self.commission_points


# Keyed by symbol; ES and NQ have different typical spreads/commissions.
COST_ASSUMPTIONS: dict[str, CostAssumptions] = {
    "ES=F": CostAssumptions(spread_points=0.25, commission_points=0.02),
    "NQ=F": CostAssumptions(spread_points=0.25, commission_points=0.02),
}


@dataclass(frozen=True)
class Config:
    db_path: Path = DB_PATH
    symbols: tuple[str, ...] = SYMBOLS
    context_symbols: tuple[str, ...] = CONTEXT_SYMBOLS
    intraday_interval: str = INTRADAY_INTERVAL
    daily_interval: str = DAILY_INTERVAL
    default_source: str = DEFAULT_SOURCE
    cost_assumptions: dict[str, CostAssumptions] = field(default_factory=lambda: COST_ASSUMPTIONS)


CONFIG = Config()
