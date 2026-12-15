"""5-year historical volatility filter + LSTM price model (research script).

Fixes vs. the first version:
* predict_future_price crashed: np.append(input_seq, [[next_price]], axis=0)
  mixed a 2-D and a 4-D array (ValueError). The prediction is now reshaped.
* Tickers updated: HDFC merged into HDFCBANK (2023); ZOMATO is now ETERNAL.
* Works with newer yfinance, which returns multi-level columns.
* Runs only under `python VolatilityCheck.py`, not on import.

Caveat: feeding each prediction back in for 1,260 steps (about 5 years)
compounds error until the forecast flattens out, and the model is never tested
on held-out data. Treat the output as a modelling exercise, not an expected
return, and do not publish it as one.
"""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler

STOCKS = ["TCS", "INFY", "RELIANCE", "ETERNAL", "PAYTM", "ADANIENT", "HDFCBANK", "ITC", "DMART"]


def _close(symbol: str, start, end) -> pd.Series:
    df = yf.download(symbol + ".NS", start=start, end=end, progress=False, auto_adjust=True)
    if df.empty:
        return pd.Series(dtype=float)
    close = df["Close"]
    if isinstance(close, pd.DataFrame):  # yfinance >= 0.2.50 multi-level columns
        close = close.iloc[:, 0]
    return close.dropna()


def calculate_annualized_volatility(symbol: str, start_date, end_date) -> float | None:
    close = _close(symbol, start_date, end_date)
    if close.empty:
        print(f"No data for {symbol}")
        return None
    return float(np.log(close / close.shift(1)).dropna().std() * np.sqrt(252))


def filter_stable_stocks(stock_list, hv_threshold=0.35):
    end_date = datetime.today()
    start_date = end_date - timedelta(days=5 * 365)
    hv = {}
    for stock in stock_list:
        v = calculate_annualized_volatility(stock, start_date.date(), end_date.date())
        if v is not None:
            hv[stock] = v
    ranked = sorted(hv.items(), key=lambda x: x[1])
    print("\nAnnualised volatility (past 5 years):")
    for stock, v in ranked:
        print(f"  {stock:10s} {v:.2f}")
    stable = [s for s, v in ranked if v < hv_threshold]
    print(f"\nHV < {hv_threshold:.2f}: {stable}")
    return stable, hv


def prepare_lstm_data(prices: pd.Series, time_steps=60):
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(prices.to_numpy().reshape(-1, 1))
    X = np.array([scaled[i - time_steps : i, 0] for i in range(time_steps, len(scaled))])
    y = np.array([scaled[i, 0] for i in range(time_steps, len(scaled))])
    return X, y, scaler


def build_lstm_model(input_shape):
    from keras import Input, Sequential
    from keras.layers import LSTM, Dense, Dropout

    model = Sequential(
        [Input(shape=input_shape), LSTM(50, return_sequences=True), Dropout(0.2), LSTM(50), Dropout(0.2), Dense(1)]
    )
    model.compile(optimizer="adam", loss="mean_squared_error")
    return model


def predict_future_price(model, prices: pd.Series, scaler, time_steps=60, days_ahead=1260) -> float:
    seq = scaler.transform(prices.to_numpy()[-time_steps:].reshape(-1, 1))
    for _ in range(days_ahead):
        nxt = model.predict(seq[-time_steps:].reshape(1, time_steps, 1), verbose=0)
        seq = np.append(seq, nxt.reshape(1, 1), axis=0)  # was [[next_price]] -> ValueError
    return float(scaler.inverse_transform(seq[-1:].reshape(-1, 1))[0, 0])


def compare_returns(stocks, start="2010-01-01", end="2024-12-31"):
    out = {}
    for stock in stocks:
        prices = _close(stock, start, end)
        if len(prices) < 200:
            continue
        X, y, scaler = prepare_lstm_data(prices)
        model = build_lstm_model((X.shape[1], 1))
        model.fit(X.reshape(X.shape[0], X.shape[1], 1), y, epochs=20, batch_size=32, verbose=0)
        future = predict_future_price(model, prices, scaler)
        out[stock] = (future - prices.iloc[-1]) / prices.iloc[-1]
    return sorted(out.items(), key=lambda x: x[1], reverse=True)


if __name__ == "__main__":
    stable, _ = filter_stable_stocks(STOCKS, hv_threshold=0.35)
    print("\nLSTM 5-year price model output (research only, not a forecast to act on):")
    for stock, ret in compare_returns(stable):
        print(f"  {stock:10s} {ret:+.2%}")
