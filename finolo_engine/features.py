"""Per-stock risk features, ported from Bearish_Test2.ipynb.

- Beta: OLS slope of stock log-returns on market log-returns.
- GARCH(1,1) volatility: mean conditional volatility of daily log-returns.
- LSTM volatility: std of an LSTM's one-step-ahead return predictions
  (window=10, 50 units, 10 epochs - identical to the notebook).
"""

import logging
import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

MIN_OBSERVATIONS = 30
TRADING_DAYS = 252


@dataclass
class StockFeatures:
    symbol: str
    n_obs: int
    beta: float | None
    garch_vol: float | None
    lstm_vol: float | None
    avg_return: float
    std_return: float
    last_price: float

    def to_dict(self) -> dict:
        return asdict(self)


def log_returns(prices: pd.Series) -> pd.Series:
    prices = prices.dropna()
    return np.log(prices / prices.shift(1)).dropna()


def max_drawdown(prices: pd.Series) -> float | None:
    """Largest peak-to-trough fall, as a negative fraction (e.g. -0.23)."""
    p = prices.dropna()
    if len(p) < 2:
        return None
    return float((p / p.cummax() - 1).min())


def estimate_beta(stock_r: pd.Series, market_r: pd.Series) -> float | None:
    combined = pd.concat([stock_r, market_r], axis=1, join="inner").dropna()
    if len(combined) < MIN_OBSERVATIONS:
        return None
    y = combined.iloc[:, 0].to_numpy()
    x = combined.iloc[:, 1].to_numpy()
    X = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)  # same estimate as sm.OLS(y, add_constant(x))
    return float(coef[1])


def garch_volatility(returns: pd.Series) -> float | None:
    from arch import arch_model

    try:
        res = arch_model(returns * 100, vol="GARCH", p=1, q=1, rescale=False).fit(disp="off")
        # conditional_volatility is already a standard deviation (in % units).
        # The notebook took an extra sqrt() here, which mixes units; fixed.
        vol = float(np.mean(res.conditional_volatility)) / 100
        return vol if math.isfinite(vol) else None
    except Exception as exc:
        log.warning("GARCH fit failed: %s", exc)
        return None


_tf_available: bool | None = None


def lstm_available() -> bool:
    global _tf_available
    if _tf_available is None:
        try:
            import tensorflow  # noqa: F401

            _tf_available = True
        except Exception:
            _tf_available = False
            log.warning("TensorFlow not installed - LSTM volatility disabled")
    return _tf_available


def lstm_volatility(returns: pd.Series, window: int = 10, epochs: int = 10, seed: int = 42) -> float | None:
    if not lstm_available() or len(returns) <= window + 5:
        return None
    import tensorflow as tf
    from sklearn.preprocessing import MinMaxScaler

    try:
        tf.keras.utils.set_random_seed(seed)
        scaler = MinMaxScaler()
        scaled = scaler.fit_transform(returns.to_numpy().reshape(-1, 1))

        X = np.array([scaled[i - window : i] for i in range(window, len(scaled))])
        y = np.array([scaled[i] for i in range(window, len(scaled))])

        model = tf.keras.Sequential(
            [tf.keras.Input(shape=(window, 1)), tf.keras.layers.LSTM(50), tf.keras.layers.Dense(1)]
        )
        model.compile(optimizer="adam", loss="mean_squared_error")
        model.fit(X, y, epochs=epochs, batch_size=8, verbose=0)

        preds = scaler.inverse_transform(model.predict(X, verbose=0))
        vol = float(np.std(preds))
        return vol if math.isfinite(vol) else None
    except Exception as exc:
        log.warning("LSTM fit failed: %s", exc)
        return None
    finally:
        tf.keras.backend.clear_session()


def compute_features(
    symbol: str,
    prices: pd.Series,
    market_returns: pd.Series,
    use_lstm: bool,
    lstm_window: int = 10,
    lstm_epochs: int = 10,
) -> StockFeatures | None:
    r = log_returns(prices)
    if len(r) < MIN_OBSERVATIONS:
        return None
    return StockFeatures(
        symbol=symbol,
        n_obs=len(r),
        beta=estimate_beta(r, market_returns),
        garch_vol=garch_volatility(r),
        lstm_vol=lstm_volatility(r, lstm_window, lstm_epochs) if use_lstm else None,
        avg_return=float(r.mean()),
        std_return=float(r.std()),
        last_price=float(prices.dropna().iloc[-1]),
    )
