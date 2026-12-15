from datetime import date

import pandas as pd
import pytest

from finolo_engine.analytics import portfolio_analytics
from finolo_engine.backtest import SELECTIONS, run_backtest
from finolo_engine.features import compute_features, estimate_beta, log_returns, max_drawdown
from finolo_engine.scoring import MODELS, resolve_model, score_universe
from finolo_engine.screener import screen, universe_metrics


def test_beta_recovers_true_value(market):
    closes, index, betas = market
    est = estimate_beta(log_returns(closes["S05"]), log_returns(index))
    assert abs(est - betas["S05"]) < 0.25


def test_garch_units_match_realised_vol(market):
    closes, index, _ = market
    f = compute_features("S03", closes["S03"], log_returns(index), use_lstm=False)
    assert 0.5 < f.garch_vol / f.std_return < 2.0  # sqrt() unit bug from the notebook is fixed


def test_scoring_ranks_by_expected_sharpe_descending(market):
    closes, index, _ = market
    mr = log_returns(index)
    feats = pd.DataFrame([compute_features(s, closes[s], mr, False).to_dict() for s in closes]).set_index("symbol")
    res = score_universe(feats, MODELS["beta_garch"])
    assert list(res.table["score"]) == sorted(res.table["score"], reverse=True)
    assert resolve_model("beta_garch_lstm", lstm_ok=False).key == "beta_garch"


def test_max_drawdown():
    assert max_drawdown(pd.Series([100, 120, 90, 130])) == pytest.approx(-0.25)


def test_portfolio_analytics_is_descriptive(market):
    closes, index, _ = market
    holdings = [
        {"symbol": "S00", "quantity": 10, "average_price": 90},
        {"symbol": "S06", "quantity": 5, "average_price": 110},
        {"symbol": "S11", "quantity": 3, "average_price": 100},
    ]
    out = portfolio_analytics(holdings, closes, index, {"S00": 0.01})
    assert abs(sum(h["weight"] for h in out["holdings"]) - 1) < 1e-3
    assert abs(sum(h["risk_contribution"] for h in out["holdings"]) - 1) < 1e-3
    assert out["portfolio"]["beta"] is not None
    assert len(out["correlation"]["matrix"]) == 3
    assert out["growth"]["portfolio"][0]["value"] == pytest.approx(100, abs=2)
    # No advice-like fields anywhere in the payload.
    text = str(out).lower()
    for word in ("signal", "recommend", "buy", "sell", "target"):
        assert word not in text


def test_screener_filters_and_user_sort(market):
    closes, index, _ = market
    rows = universe_metrics(closes, index)
    assert len(rows) == 12
    low_beta = screen(rows, {"beta": (None, 1.0)}, sort="beta")
    assert low_beta and all(r["beta"] <= 1.0 for r in low_beta)
    assert [r["beta"] for r in low_beta] == sorted(r["beta"] for r in low_beta)
    assert [r["symbol"] for r in screen(rows)] == sorted(r["symbol"] for r in rows)
    with pytest.raises(ValueError):
        screen(rows, {"score": (0, None)})


def test_backtest_compares_selection_rules(market):
    closes, index, _ = market
    out = run_backtest(closes, index, date(2022, 1, 3), date(2022, 6, 30), holding_days=40, top_n=3, use_lstm=False)
    assert {s["key"] for s in out["strategies"]} == set(SELECTIONS)
    assert out["holding"]["start"] > "2022-06-01" and out["holding"]["days"] == 40
    by_key = {s["key"]: s for s in out["strategies"]}
    best = {x["symbol"] for x in by_key["expected_sharpe"]["stocks"]}
    worst = {x["symbol"] for x in by_key["notebook_ascending"]["stocks"]}
    assert not best & worst  # corrected vs original sort pick opposite ends
    assert out["benchmark"]["curve"][0]["value"] == pytest.approx(100)


def test_backtest_validates_windows(market):
    closes, index, _ = market
    with pytest.raises(ValueError):
        run_backtest(closes, index, date(2022, 6, 1), date(2022, 1, 1), use_lstm=False)
    with pytest.raises(ValueError):
        run_backtest(closes, index, date(2022, 1, 3), date(2023, 6, 1), use_lstm=False)
