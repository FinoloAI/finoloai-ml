# finoloai-ml

Risk analytics and research models behind **Finolo AI**, packaged as `finolo_engine` and used by
[finoloai-app](https://github.com/FinoloAI/finoloai-app).

```bash
pip install "finolo-engine @ git+https://github.com/FinoloAI/finoloai-ml@v0.1.0"
pip install "finolo-engine[lstm] @ git+https://github.com/FinoloAI/finoloai-ml@v0.1.0"   # + TensorFlow for LSTM models
```

## What's inside

| Module | What it does |
|---|---|
| `finolo_engine.features` | Beta (OLS against NIFTY 50), GARCH(1,1) conditional volatility and LSTM volatility per stock, from daily log returns |
| `finolo_engine.scoring` | The four model variants from [`Bearish_Test2.ipynb`](https://github.com/anweshaban21/finmodel-lab/blob/main/Bearish_Test2.ipynb): Beta+LSTM, Beta+GARCH, Beta+GARCH+LSTM and LSTM+GARCH. Each regresses risk features on Sharpe ratio across a universe of stocks |
| `finolo_engine.analytics` | **Descriptive** analytics for a portfolio someone already holds: beta, realised and GARCH volatility, drawdown, correlation matrix, risk contribution, sector mix, growth vs NIFTY |
| `finolo_engine.screener` | **User-driven** filters on historical metrics. The user picks every filter and the sort order; there is no house ranking |
| `finolo_engine.backtest` | **Strategy Lab**: fit a model on a past period, form portfolios with several selection rules, and measure what happened next |
| `finolo_engine.data` / `universe` | Yahoo Finance closes; NIFTY 50 constituents and sectors |
| `models/Volatility/*.py` | The original research scripts, with their bugs fixed (see below) |
| `Data/` | Daily prices for 16 NSE stocks + NIFTY 50, 2000–2024 |

### Regulatory scope

Finolo is built to be used **without SEBI Research Analyst / Investment Adviser registration**. The engine
therefore never turns live or recent data into buy/sell/hold calls, ratings, targets or forecasts.
Model scoring is used only inside the backtest, on past periods. Callers serving the public must apply
SEBI's lag on price data used for education (`PUBLIC_DATA_LAG_DAYS` in finoloai-app). This is not legal
advice: have a securities lawyer review before launch.

## Findings

### 1. The notebook's sort direction picked the riskiest stocks

The weights are fitted against Sharpe ratio, so a *low* weighted score means a *low* expected Sharpe.
The notebook sorted ascending and called those "safest". Replaying the notebook's own bearish window
(formation 1 Sep – 31 Dec 2022, then holding equal-weight for 63 trading days, Beta+GARCH model, same 15 stocks):

| Selection rule | Stocks | Next 63 days | Max drawdown |
|---|---|---|---|
| Notebook's original (ascending) sort | ETERNAL (Zomato), ASIANPAINT, SUNPHARMA, TITAN, MARUTI | **−5.00%** | −7.43% |
| Corrected (highest expected Sharpe) | HDFCBANK, RELIANCE, LT, ICICIBANK, BAJAJ-AUTO | **+0.83%** | −5.12% |
| Lowest beta | ASIANPAINT, SUNPHARMA, TITAN, ITC, MARUTI | +0.71% | −3.24% |
| Lowest GARCH volatility | SUNPHARMA, BAJAJ-AUTO, ICICIBANK, TCS, LT | +2.54% | −4.89% |
| NIFTY 50 | — | −3.91% | — |
| Equal-weight universe | all 15 | −0.46% | — |

This is a single period. It illustrates the bug and is not evidence that any rule works in general.

### 2. Other fixes

- **GARCH units:** `np.mean(np.sqrt(conditional_volatility))` took the square root of a value that is already a
  standard deviation. Fixed to `np.mean(conditional_volatility)`.
- **`calcBeta.py`:** paired stock and index rows by *row number*. The CSVs start on different dates, so every
  beta was close to 0 (TCS −0.08, ZOMATO −0.06) and the "beta < 1" filter kept everything. Prices are now
  aligned by date (TCS 0.75, ZOMATO 1.34), and NIFTY50 is no longer treated as a stock.
- **`VolatilityCheck.py`:** `np.append(input_seq, [[next_price]], axis=0)` raised a `ValueError` (2-D vs 4-D).
  Tickers updated (HDFC → HDFCBANK, ZOMATO → ETERNAL). The 5-year recursive price forecast is kept as a
  modelling exercise, with a warning that compounding error makes it unusable as an expected return.
- **`VolatileCheck2.py`:** the commented-out CAGR step now works (it computed years from row numbers).
- **Housekeeping:** the hard-coded Windows paths are gone, scripts run only under `python script.py`, and the
  duplicate copies in `models/` root were removed (`models/Volatility/` is canonical).

## Development

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev,scripts]"
pytest -q                                          # offline: synthetic data + Data/ CSVs
cd models/Volatility && python calcBeta.py
```

CI runs the tests on Python 3.11–3.13 for every push and pull request. Tag a release (`git tag v0.x.y`)
to publish a version that finoloai-app can pin.
