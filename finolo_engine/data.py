"""Market data access (Yahoo Finance via yfinance)."""

import logging
import threading
import time
from datetime import date, timedelta

import pandas as pd

log = logging.getLogger(__name__)

# yf.download keeps per-call results in module-level globals, so two downloads
# running at the same time in one process can swap data between them. That
# silently corrupted a backtest during testing (one stock's prices came from
# another request). Serialise all downloads in the process.
_DOWNLOAD_LOCK = threading.Lock()


def fetch_closes(tickers: list[str], start: date, end: date, retries: int = 2) -> pd.DataFrame:
    """Adjusted daily closes, one column per ticker. Missing tickers are dropped."""
    import yfinance as yf

    tickers = sorted(set(tickers))
    if not tickers:
        return pd.DataFrame()

    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            with _DOWNLOAD_LOCK:
                raw = yf.download(
                    tickers,
                    start=start.isoformat(),
                    end=(end + timedelta(days=1)).isoformat(),
                    auto_adjust=True,
                    progress=False,
                    threads=True,
                    group_by="column",
                )
            break
        except Exception as exc:  # network hiccups
            last_exc = exc
            log.warning("yfinance download failed (attempt %s): %s", attempt + 1, exc)
            time.sleep(1.5 * (attempt + 1))
    else:
        raise RuntimeError(f"Market data download failed: {last_exc}")

    if raw is None or raw.empty:
        return pd.DataFrame()

    if isinstance(raw.columns, pd.MultiIndex):
        closes = raw["Close"]
    else:
        closes = raw[["Close"]].rename(columns={"Close": tickers[0]})

    if isinstance(closes, pd.Series):
        closes = closes.to_frame(tickers[0])

    closes.index = pd.to_datetime(closes.index).tz_localize(None)
    return closes.dropna(axis=1, how="all").sort_index()
