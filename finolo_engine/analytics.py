"""Descriptive risk analytics for a portfolio the user already holds.

Everything here describes the *past* behaviour of the user's own holdings over a
lookback window: beta, realised and GARCH volatility, drawdowns, correlation and
how much each holding contributes to total risk. It deliberately produces no
buy / sell / hold signal, rating, target or forecast.
"""

import math

import numpy as np
import pandas as pd

from .features import TRADING_DAYS, estimate_beta, log_returns, max_drawdown
from .universe import sector_of


def _num(x, nd: int = 4):
    if x is None:
        return None
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return round(f, nd) if math.isfinite(f) else None


def _curve(series: pd.Series, max_points: int = 260) -> list[dict]:
    s = series.dropna()
    if s.empty:
        return []
    step = max(1, math.ceil(len(s) / max_points))
    s = s.iloc[::step]
    return [{"date": d.date().isoformat(), "value": round(float(v), 3)} for d, v in s.items()]


def _stats(r: pd.Series) -> dict:
    """Annualised return / volatility / Sharpe (risk-free 0) from daily log returns."""
    if len(r) < 2:
        return {"annual_return": None, "annual_volatility": None, "sharpe": None}
    ann_ret = float(r.mean() * TRADING_DAYS)
    ann_vol = float(r.std() * math.sqrt(TRADING_DAYS))
    return {
        "annual_return": _num(ann_ret),
        "annual_volatility": _num(ann_vol),
        "sharpe": _num(ann_ret / ann_vol) if ann_vol > 0 else None,
    }


def portfolio_analytics(
    holdings: list[dict],
    closes: pd.DataFrame,
    index_closes: pd.Series,
    garch_vols: dict[str, float | None] | None = None,
) -> dict:
    """
    holdings:     [{"symbol", "quantity", "average_price"}]
    closes:       daily closes over the lookback window, one column per symbol
    index_closes: benchmark (NIFTY 50) closes over the same window
    garch_vols:   optional daily GARCH(1,1) volatility per symbol
    """
    garch_vols = garch_vols or {}
    market_r = log_returns(index_closes)
    returns = closes.apply(log_returns)

    rows = []
    for h in holdings:
        sym = h["symbol"]
        qty, avg = float(h["quantity"]), float(h["average_price"])
        price = float(closes[sym].dropna().iloc[-1]) if sym in closes and closes[sym].notna().any() else None
        value = (price if price is not None else avg) * qty
        rows.append({"symbol": sym, "qty": qty, "avg": avg, "price": price, "value": value})

    total_value = sum(r["value"] for r in rows)
    total_invested = sum(r["qty"] * r["avg"] for r in rows)
    weights = {r["symbol"]: (r["value"] / total_value if total_value else 0.0) for r in rows}

    # ---- Portfolio return series (current weights applied to the window) ----
    held = [s for s in weights if s in returns.columns and returns[s].notna().sum() > 1]
    port_r = None
    risk_contrib: dict[str, float] = {}
    corr = None
    if held:
        w = np.array([weights[s] for s in held])
        w = w / w.sum()
        R = returns[held].fillna(0.0)
        port_r = (R * w).sum(axis=1)
        cov = R.cov().to_numpy()
        port_var = float(w @ cov @ w)
        if port_var > 0:
            rc = w * (cov @ w) / port_var
            risk_contrib = dict(zip(held, rc.tolist()))
        if len(held) > 1:
            corr = returns[held].corr()

    # ---- Holdings ----
    holdings_out = []
    for r in rows:
        sym = r["symbol"]
        invested = r["qty"] * r["avg"]
        series = closes[sym] if sym in closes else pd.Series(dtype=float)
        sr = returns[sym].dropna() if sym in returns else pd.Series(dtype=float)
        g = garch_vols.get(sym)
        holdings_out.append(
            {
                "symbol": sym,
                "sector": sector_of(sym),
                "quantity": _num(r["qty"]),
                "average_price": _num(r["avg"], 2),
                "last_price": _num(r["price"], 2),
                "value": _num(r["value"], 2),
                "invested": _num(invested, 2),
                "pnl": _num(r["value"] - invested, 2),
                "pnl_pct": _num((r["value"] - invested) / invested) if invested else None,
                "weight": _num(weights[sym]),
                "beta": _num(estimate_beta(sr, market_r)) if len(sr) else None,
                "garch_volatility": _num(g * math.sqrt(TRADING_DAYS)) if g else None,
                "max_drawdown": _num(max_drawdown(series)),
                "risk_contribution": _num(risk_contrib.get(sym)),
                **_stats(sr),
            }
        )
    holdings_out.sort(key=lambda x: x["value"] or 0, reverse=True)

    # ---- Portfolio summary ----
    sectors: dict[str, float] = {}
    for sym, w in weights.items():
        sectors[sector_of(sym)] = sectors.get(sector_of(sym), 0.0) + w
    betas = [(weights[h["symbol"]], h["beta"]) for h in holdings_out if h["beta"] is not None]
    bw = sum(w for w, _ in betas)
    avg_corr = None
    if corr is not None:
        vals = corr.to_numpy()[np.triu_indices(len(corr), k=1)]
        avg_corr = float(np.nanmean(vals)) if len(vals) else None

    portfolio = {
        "total_value": _num(total_value, 2),
        "total_invested": _num(total_invested, 2),
        "total_pnl": _num(total_value - total_invested, 2),
        "total_pnl_pct": _num((total_value - total_invested) / total_invested) if total_invested else None,
        "num_holdings": len(rows),
        "beta": _num(sum(w * b for w, b in betas) / bw) if bw else None,
        "largest_weight": _num(max(weights.values())) if weights else None,
        "effective_holdings": _num(1 / sum(w * w for w in weights.values()), 2) if weights else None,
        "average_correlation": _num(avg_corr, 3),
        "sector_allocation": [{"sector": k, "weight": _num(v)} for k, v in sorted(sectors.items(), key=lambda kv: -kv[1])],
        "max_drawdown": _num(max_drawdown(np.exp(port_r.cumsum()))) if port_r is not None else None,
        **(_stats(port_r) if port_r is not None else _stats(pd.Series(dtype=float))),
    }

    benchmark = {
        "name": "NIFTY 50",
        "max_drawdown": _num(max_drawdown(index_closes)),
        **_stats(market_r),
    }

    growth = None
    if port_r is not None:
        aligned = pd.concat([port_r, market_r], axis=1, join="inner").fillna(0.0)
        aligned.columns = ["portfolio", "benchmark"]
        growth = {
            "portfolio": _curve(100 * np.exp(aligned["portfolio"].cumsum())),
            "benchmark": _curve(100 * np.exp(aligned["benchmark"].cumsum())),
        }

    return {
        "portfolio": portfolio,
        "benchmark": benchmark,
        "holdings": holdings_out,
        "correlation": (
            {"symbols": list(corr.columns), "matrix": [[_num(v, 3) for v in row] for row in corr.to_numpy()]}
            if corr is not None
            else None
        ),
        "growth": growth,
    }
