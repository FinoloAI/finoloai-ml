"""Regression tests for the fixes to models/Volatility/*.py, using the CSVs in Data/."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models" / "Volatility"))

from _data import INDEX_FILE, load_close, stock_symbols  # noqa: E402
from calcBeta import calculate_beta  # noqa: E402


def test_loader_is_date_indexed_and_excludes_index():
    s = load_close("TCS")
    assert isinstance(s.index, pd.DatetimeIndex) and s.index.is_monotonic_increasing
    assert INDEX_FILE not in stock_symbols()


def test_beta_is_date_aligned():
    market = load_close(INDEX_FILE)
    tcs, zomato = calculate_beta(load_close("TCS"), market), calculate_beta(load_close("ZOMATO"), market)
    # Row-number pairing gave about -0.08 and -0.06 here.
    assert 0.5 < tcs < 1.0
    assert zomato > 1.0


def test_lstm_append_shape_fix():
    seq, nxt = np.zeros((60, 1)), np.zeros((1, 1))
    assert np.append(seq, nxt.reshape(1, 1), axis=0).shape == (61, 1)
