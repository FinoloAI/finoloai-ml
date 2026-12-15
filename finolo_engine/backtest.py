"""Strategy Lab: replay the Bearish_Test2 models on a historical period.

1. Fit the chosen model (Beta / GARCH / LSTM features -> Sharpe regression) on a
   past *formation* window, exactly as the notebook does.
2. Form equal-weight portfolios with several selection rules, including the
   notebook's original (ascending) sort, so the two can be compared.
3. Measure what those portfolios actually did over the *holding* period that
   followed, against NIFTY 50 and an equal-weight universe.

This is research on past data. Callers serving the public must make sure the
whole holding period ends before the regulator-mandated data lag.
"""

import math
from datetime import date

import numpy as np
import pandas as pd

from .features import compute_features, log_returns, lstm_available, max_drawdown
from .scoring import resolve_model, score_universe
from .universe import sector_of

SELECTIONS = {
    "expected_sharpe": "Highest model-expected Sharpe (corrected sort)",
    "notebook_ascending": "Lowest risk score (notebook's original sort)",
    "lowest_beta": "Lowest beta",
    "lowest_volatility": "Lowest GARCH volatility",
}

PRESETS = [
    {
        "key": "bearish_2022",
        "label": "Bearish period, Sep–Dec 2022 (notebook)",
        "formation_start": "2022-09-01",
        "formation_end": "2022-12-31",
        "holding_days": 63,
    },
    {
        "key": "covid_2020",
        "label": "COVID crash, Jan–Mar 2020",
        "formation_start": "2020-01-01",
        "formation_end": "2020-03-31",
        "holding_days": 126,
    },
    {
        "key": "bull_2023",
        "label": "Bull run, Apr–Sep 2023",
        "formation_start": "2023-04-01",
        "formation_end": "2023-09-30",
        "holding_days": 63,
    },
]


def _num(x, nd: int = 4):
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return round(f, nd) if math.isfinite(f) else None


def _ew_curve(prices: pd.DataFrame) -> pd.Series:
    """Equal-weight buy-and-hold growth of 100, rebased at the first row."""
    p = prices.dropna(axis=1, how="any")
    if p.empty:
        return pd.Series(dtype=float)
    return 100 * (p / p.iloc[0]).mean(axis=1)


def _curve_points(s: pd.Series) -> list[dict]:
    return [{"date": d.date().isoformat(), "value": round(float(v), 3)} for d, v in s.dropna().items()]


def _summary(curve: pd.Series) -> dict:
    if curve.empty:
        return {"total_return": None, "max_drawdown": None}
    return {"total_return": _num(curve.iloc[-1] / curve.iloc[0] - 1), "max_drawdown": _num(max_drawdown(curve))}


def run_backtest(
    closes: pd.DataFrame,
    index_closes: pd.Series,
    formation_start: date,
    formation_end: date,
    holding_days: int = 63,
    model_key: str = "beta_garch",
    top_n: int = 5,
    use_lstm: bool = True,
    lstm_window: int = 10,
    lstm_epochs: int = 10,
) -> dict:
    """closes / index_closes must cover formation_start .. formation_end + holding period."""
    fs, fe = pd.Timestamp(formation_start), pd.Timestamp(formation_end)
    if fe <= fs:
        raise ValueError("Formation end must be after formation start")

    spec = resolve_model(model_key, use_lstm and lstm_available())
    lstm_on = spec.needs_lstm

    form = closes[(closes.index >= fs) & (closes.index <= fe)]
    form_idx = index_closes[(index_closes.index >= fs) & (index_closes.index <= fe)]
    after = closes[closes.index > fe].iloc[:holding_days]
    after_idx = index_closes[index_closes.index > fe].iloc[:holding_days]
    if len(form_idx) < 30:
        raise ValueError("Formation window needs at least ~30 trading days of data")
    if len(after) < 5:
        raise ValueError("Not enough data after the formation window for the holding period")

    market_r = log_returns(form_idx)
    rows = []
    for sym in form.columns:
        f = compute_features(sym, form[sym], market_r, lstm_on, lstm_window, lstm_epochs)
        if f is not None:
            rows.append(f.to_dict())
    if not rows:
        raise ValueError("No stock had enough data in the formation window")
    feats = pd.DataFrame(rows).set_index("symbol")
    if "lstm_vol" not in feats:
        feats["lstm_vol"] = np.nan
    feats = feats.astype({"beta": float, "garch_vol": float, "lstm_vol": float})
    scored = score_universe(feats, spec)
    table = scored.table

    # Hold from the last formation close through the holding period.
    hold_prices = pd.concat([form.iloc[[-1]], after])
    hold_index = pd.concat([form_idx.iloc[[-1]], after_idx])
    fwd = (hold_prices.iloc[-1] / hold_prices.iloc[0] - 1).to_dict()

    picks = {
        "expected_sharpe": table.sort_values("score", ascending=False).index[:top_n],
        "notebook_ascending": table.sort_values("score", ascending=True).index[:top_n],
        "lowest_beta": table.sort_values("beta").index[:top_n],
        "lowest_volatility": table.sort_values("garch_vol").index[:top_n],
    }

    benchmark_curve = 100 * hold_index / hold_index.iloc[0]
    universe_curve = _ew_curve(hold_prices[[s for s in table.index if s in hold_prices]])
    strategies = []
    for key, syms in picks.items():
        curve = _ew_curve(hold_prices[list(syms)])
        strategies.append(
            {
                "key": key,
                "label": SELECTIONS[key],
                "stocks": [
                    {
                        "symbol": s,
                        "sector": sector_of(s),
                        "beta": _num(table.loc[s, "beta"]),
                        "garch_vol": _num(table.loc[s, "garch_vol"], 5),
                        "lstm_vol": _num(table.loc[s, "lstm_vol"], 5),
                        "score": _num(table.loc[s, "score"]),
                        "forward_return": _num(fwd.get(s)),
                    }
                    for s in syms
                ],
                **_summary(curve),
                "curve": _curve_points(curve),
            }
        )

    return {
        "model": {
            "key": spec.key,
            "label": spec.label,
            "requested": model_key,
            "lstm_enabled": lstm_on,
            "weights": {k: _num(v, 6) for k, v in scored.weights.items()},
            "intercept": _num(scored.intercept, 6),
            "r2": _num(scored.r2),
        },
        "formation": {
            "start": form.index.min().date().isoformat(),
            "end": form.index.max().date().isoformat(),
            "stocks": len(table),
        },
        "holding": {
            "start": hold_prices.index.min().date().isoformat(),
            "end": hold_prices.index.max().date().isoformat(),
            "days": len(after),
        },
        "strategies": strategies,
        "benchmark": {"label": "NIFTY 50", **_summary(benchmark_curve), "curve": _curve_points(benchmark_curve)},
        "universe": {"label": "Equal-weight universe", **_summary(universe_curve), "curve": _curve_points(universe_curve)},
        "features": [
            {
                "symbol": s,
                "beta": _num(r["beta"]),
                "garch_vol": _num(r["garch_vol"], 5),
                "lstm_vol": _num(r["lstm_vol"], 5),
                "sharpe": _num(r["sharpe"]),
                "score": _num(r["score"]),
                "forward_return": _num(fwd.get(s)),
            }
            for s, r in table.iterrows()
        ],
    }
