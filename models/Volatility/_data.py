"""Shared loader for the CSVs in Data/ (yfinance export with a 3-row header)."""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "Data"
INDEX_FILE = "NIFTY50"


def load_close(symbol: str) -> pd.Series:
    """Daily close prices indexed by date (so different stocks can be aligned by date)."""
    df = pd.read_csv(DATA_DIR / f"{symbol}.csv", skiprows=[1, 2])  # drop the "Ticker" and "Date" rows
    df = df.rename(columns={"Price": "Date"})
    df["Date"] = pd.to_datetime(df["Date"])
    close = pd.to_numeric(df["Close"], errors="coerce")
    return pd.Series(close.to_numpy(), index=df["Date"], name=symbol).dropna().sort_index()


def stock_symbols() -> list[str]:
    """All stock CSVs in Data/, excluding the market index."""
    return sorted(p.stem for p in DATA_DIR.glob("*.csv") if p.stem != INDEX_FILE)
