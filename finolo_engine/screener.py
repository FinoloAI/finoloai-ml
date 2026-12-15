"""User-driven stock screener.

The user chooses every filter and the sort order; the engine only applies them
to historical metrics. There is no house ranking, score or "top pick". Callers
serving the public should compute metrics on data that is at least the
regulator-mandated number of days old (see finoloai-app's PUBLIC_DATA_LAG_DAYS).
"""

import math

import pandas as pd

from .features import TRADING_DAYS, estimate_beta, log_returns, max_drawdown
from .universe import sector_of

# field -> (label, unit) ; unit is used by the UI for formatting
FIELDS: dict[str, tuple[str, str]] = {
    "beta": ("Beta vs NIFTY 50", "ratio"),
    "annual_volatility": ("Volatility (annualised)", "pct"),
    "garch_volatility": ("GARCH volatility (annualised)", "pct"),
    "annual_return": ("Return (annualised)", "pct"),
    "sharpe": ("Sharpe ratio (rf = 0)", "ratio"),
    "max_drawdown": ("Max drawdown", "pct"),
}
SORTABLE = {"symbol", "sector", *FIELDS}


def _num(x, nd: int = 4):
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return round(f, nd) if math.isfinite(f) else None


def universe_metrics(
    closes: pd.DataFrame, index_closes: pd.Series, garch_vols: dict[str, float | None] | None = None
) -> list[dict]:
    garch_vols = garch_vols or {}
    market_r = log_returns(index_closes)
    rows = []
    for sym in closes.columns:
        p = closes[sym].dropna()
        r = log_returns(p)
        if len(r) < 30:
            continue
        ann_ret = float(r.mean() * TRADING_DAYS)
        ann_vol = float(r.std() * math.sqrt(TRADING_DAYS))
        g = garch_vols.get(sym)
        rows.append(
            {
                "symbol": sym,
                "sector": sector_of(sym),
                "beta": _num(estimate_beta(r, market_r)),
                "annual_volatility": _num(ann_vol),
                "garch_volatility": _num(g * math.sqrt(TRADING_DAYS)) if g else None,
                "annual_return": _num(ann_ret),
                "sharpe": _num(ann_ret / ann_vol) if ann_vol > 0 else None,
                "max_drawdown": _num(max_drawdown(p)),
            }
        )
    return rows


def screen(
    rows: list[dict],
    filters: dict[str, tuple[float | None, float | None]] | None = None,
    sectors: list[str] | None = None,
    sort: str = "symbol",
    descending: bool = False,
) -> list[dict]:
    """filters: {field: (min, max)} with None meaning unbounded."""
    filters = filters or {}
    unknown = set(filters) - set(FIELDS)
    if unknown:
        raise ValueError(f"Unknown filter field(s): {', '.join(sorted(unknown))}")
    if sort not in SORTABLE:
        raise ValueError(f"Cannot sort by {sort!r}")

    out = []
    for row in rows:
        if sectors and row["sector"] not in sectors:
            continue
        ok = True
        for field, (lo, hi) in filters.items():
            v = row.get(field)
            if v is None or (lo is not None and v < lo) or (hi is not None and v > hi):
                ok = False
                break
        if ok:
            out.append(row)

    present = [r for r in out if r.get(sort) is not None]
    missing = [r for r in out if r.get(sort) is None]
    present.sort(key=lambda r: r[sort], reverse=descending)
    return present + missing
