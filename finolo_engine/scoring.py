"""Cross-sectional scoring, ported from Bearish_Test2.ipynb.

Used by the historical Strategy Lab (backtest.py) only. Finolo does not show
model scores for live / recent data, so it never issues buy/sell/hold calls.

For each model the notebook:
  1. computes per-stock features (beta / GARCH vol / LSTM vol),
  2. computes a Sharpe-style target  avg_return / volatility,
  3. fits LinearRegression(features -> Sharpe) across the stock universe,
  4. scores every stock with the learned weights.

Fix vs. notebook: the weights are learned against Sharpe, so a *higher* weighted
score means a *higher* expected risk-adjusted return. The notebook sorted ascending
and labelled the lowest scores "safest" - which ranked the most volatile names
(e.g. beta 2.2) on top. Here stocks are ranked by expected Sharpe, descending.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    features: tuple[str, ...]
    vol_for_sharpe: tuple[str, ...]  # vol columns averaged to form the Sharpe denominator
    needs_lstm: bool


MODELS: dict[str, ModelSpec] = {
    "beta_lstm": ModelSpec("beta_lstm", "Beta + LSTM", ("beta", "lstm_vol"), ("lstm_vol",), True),
    "beta_garch": ModelSpec("beta_garch", "Beta + GARCH", ("beta", "garch_vol"), ("garch_vol",), False),
    "beta_garch_lstm": ModelSpec(
        "beta_garch_lstm", "Beta + GARCH + LSTM", ("beta", "garch_vol", "lstm_vol"), ("garch_vol", "lstm_vol"), True
    ),
    "lstm_garch": ModelSpec(
        "lstm_garch", "LSTM + GARCH", ("garch_vol", "lstm_vol"), ("garch_vol", "lstm_vol"), True
    ),
}

FALLBACK_MODEL = "beta_garch"


def resolve_model(key: str, lstm_ok: bool) -> ModelSpec:
    spec = MODELS.get(key) or MODELS[FALLBACK_MODEL]
    if spec.needs_lstm and not lstm_ok:
        return MODELS[FALLBACK_MODEL]
    return spec


@dataclass
class ScoreResult:
    table: pd.DataFrame  # indexed by symbol, includes 'sharpe', 'score', 'percentile'
    weights: dict[str, float]
    intercept: float
    model: ModelSpec
    r2: float | None


def score_universe(features: pd.DataFrame, spec: ModelSpec) -> ScoreResult:
    """features: DataFrame indexed by symbol with columns beta, garch_vol, lstm_vol, avg_return."""
    cols = list(spec.features)
    df = features.copy()
    vol = df[list(spec.vol_for_sharpe)].mean(axis=1)
    df["sharpe"] = np.where(vol > 0, df["avg_return"] / vol, 0.0)
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=[*cols, "sharpe"])

    if df.empty:
        return ScoreResult(df.assign(score=[], percentile=[]), {}, 0.0, spec, None)

    if len(df) >= len(cols) + 3:
        reg = LinearRegression().fit(df[cols].to_numpy(), df["sharpe"].to_numpy())
        weights = {c: float(w) for c, w in zip(cols, reg.coef_)}
        intercept = float(reg.intercept_)
        df["score"] = reg.predict(df[cols].to_numpy())
        r2 = float(reg.score(df[cols].to_numpy(), df["sharpe"].to_numpy()))
    else:
        # Too few stocks for a stable regression: rank on realised Sharpe directly.
        weights, intercept, r2 = {}, 0.0, None
        df["score"] = df["sharpe"]

    df["percentile"] = df["score"].rank(pct=True)
    df = df.sort_values("score", ascending=False)
    return ScoreResult(df, weights, intercept, spec, r2)
