"""Volatility and CAGR of each stock in Data/.

1. Daily log-return volatility per stock; drop the 25% most volatile.
2. CAGR per stock from its first to last close (now computed from real dates).
3. Candidates = low volatility AND CAGR above a target, sorted by volatility.

Fixes vs. the first version: NIFTY50.csv is no longer treated as a stock, the
data path is relative to the repo, and the commented-out CAGR step works
(it previously computed "years" from row numbers).
"""

import numpy as np
import pandas as pd

from _data import load_close, stock_symbols

TARGET_CAGR = 0.0371


def calculate_cagr(start_price: float, end_price: float, years: float) -> float:
    return (end_price / start_price) ** (1 / years) - 1


def main() -> None:
    vol, cagr = {}, {}
    for stock in stock_symbols():
        close = load_close(stock)
        returns = np.log(close / close.shift(1)).dropna()
        vol[stock] = returns.std()
        years = (close.index[-1] - close.index[0]).days / 365.25
        if years > 0:
            cagr[stock] = calculate_cagr(close.iloc[0], close.iloc[-1], years)

    vol, cagr = pd.Series(vol), pd.Series(cagr)
    low_vol = vol[vol < vol.quantile(0.75)]
    print("Less volatile stocks (bottom 75%):", sorted(low_vol.index))

    final = low_vol[low_vol.index.isin(cagr[cagr > TARGET_CAGR].index)].sort_values()
    print(f"\nLow volatility and CAGR > {TARGET_CAGR:.2%} (sorted by volatility):")
    for stock in final.index:
        print(f"  {stock:12s} CAGR = {cagr[stock]:7.2%}   daily vol = {vol[stock]:.2%}")


if __name__ == "__main__":
    main()
