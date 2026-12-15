"""Beta of each stock in Data/ against NIFTY 50, and the stocks with beta < 1.

Fixes vs. the first version:
* Prices are aligned by DATE. Previously stock and index rows were paired by row
  number, but the CSVs start on different dates (NIFTY50 2007, TCS 2002,
  ZOMATO 2021, ...), so every beta came out close to 0 and the "beta < 1"
  filter let every stock through.
* NIFTY50.csv is no longer treated as a stock.
* Covariance and variance use the same degrees of freedom (ddof=1).
"""

import numpy as np
import pandas as pd

from _data import INDEX_FILE, load_close, stock_symbols


def calculate_beta(stock_close: pd.Series, market_close: pd.Series) -> float:
    df = pd.concat({"stock": stock_close, "market": market_close}, axis=1, join="inner").dropna()
    r = np.log(df / df.shift(1)).dropna()
    covariance = np.cov(r["stock"], r["market"], ddof=1)[0][1]
    return covariance / np.var(r["market"], ddof=1)


def main() -> None:
    market = load_close(INDEX_FILE)
    betas = {s: calculate_beta(load_close(s), market) for s in stock_symbols()}
    for stock, beta in sorted(betas.items(), key=lambda kv: kv[1]):
        print(f"{stock:12s} beta = {beta:.3f}")
    print("\nStocks with beta < 1:", [s for s, b in betas.items() if b < 1])


if __name__ == "__main__":
    main()
