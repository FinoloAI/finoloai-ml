"""Black-Scholes price of a European call, using historical volatility.

Fixes vs. the first version: runs only as a script, uses .iloc[0] (positional
indexing on a date index is deprecated), handles yfinance's multi-level columns,
and defaults to an NSE stock with an Indian risk-free rate.
"""

import numpy as np
import yfinance as yf
from scipy.stats import norm


def _close(ticker: str, period: str):
    c = yf.download(ticker, period=period, progress=False, auto_adjust=True)["Close"]
    return c.iloc[:, 0] if c.ndim == 2 else c


def get_stock_volatility(ticker: str, period: str = "1y") -> float:
    close = _close(ticker, period)
    return float(np.log(close / close.shift(1)).dropna().std() * np.sqrt(252))


def black_scholes_call(S: float, K: float, T: float, r: float, sigma: float) -> float:
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return float(S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2))


if __name__ == "__main__":
    ticker = "RELIANCE.NS"
    S = float(_close(ticker, "5d").iloc[-1])
    sigma = get_stock_volatility(ticker)
    price = black_scholes_call(S, K=S, T=2, r=0.065, sigma=sigma)  # at-the-money, 2 years, ~6.5% rate
    print(f"{ticker}: spot {S:.2f}, volatility {sigma:.1%}, 2-year ATM call ≈ {price:.2f}")
