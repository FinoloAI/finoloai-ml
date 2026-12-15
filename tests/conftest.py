import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def market():
    """Synthetic universe: 12 stocks with known betas, plus an index. No network."""
    rng = np.random.default_rng(0)
    days = 260
    idx = pd.bdate_range("2022-01-03", periods=days)
    m = rng.normal(0.0003, 0.01, days)
    prices, betas = {}, {}
    for i in range(12):
        b = 0.4 + i * 0.15
        r = b * m + rng.normal(0.0002 * (i % 4), 0.005 + 0.001 * i, days)
        sym = f"S{i:02d}"
        prices[sym] = 100 * np.exp(np.cumsum(r))
        betas[sym] = b
    closes = pd.DataFrame(prices, index=idx)
    index = pd.Series(10000 * np.exp(np.cumsum(m)), index=idx)
    return closes, index, betas
