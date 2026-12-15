"""finolo_engine: risk analytics and research models behind Finolo AI.

Modules
-------
features   Beta, GARCH(1,1) and LSTM volatility per stock (ported from Bearish_Test2.ipynb)
scoring    Regression of risk features on Sharpe ratio (the notebook's four model variants)
analytics  Descriptive risk analytics for a user's own portfolio (no signals)
screener   User-driven filtering of historical metrics (no house ranking)
backtest   Strategy Lab: replay the models on past periods and measure what happened
data       Daily closes from Yahoo Finance
universe   NIFTY 50 constituents and sectors
"""

__version__ = "0.1.1"
