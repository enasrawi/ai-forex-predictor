from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timezone
from threading import Lock
import time

app = FastAPI(title="EUR/USD Signal Lab")
SYMBOL = "EURUSD=X"
CACHE = {"time": 0, "data": None}
LOCK = Lock()
CACHE_SECONDS = 45

def market_data():
    now = time.time()
    with LOCK:
        if CACHE["data"] is not None and now - CACHE["time"] < CACHE_SECONDS:
            return CACHE["data"], True
        try:
            data = yf.download(SYMBOL, period="1d", interval="1m",
                               progress=False, auto_adjust=True,
                               threads=False, timeout=20)
            if data is None or data.empty:
                raise ValueError("The free data provider returned no one-minute candles.")
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)
            required = {"Open", "High", "Low", "Close"}
            if not required.issubset(set(data.columns)):
                raise ValueError("Market data is missing required candle fields.")
            data = data[list(required)].sort_index().dropna()
            CACHE.update({"time": now, "data": data})
            return data, False
        except Exception as exc:
            if CACHE["data"] is not None and now - CACHE["time"] < 300:
                return CACHE["data"], True
            msg = str(exc).lower()
            if "rate" in msg or "too many requests" in msg:
                raise ValueError("The free market-data provider is rate-limiting requests. Wait and retry.")
            raise ValueError("Live one-minute data is temporarily unavailable. Try again later.") from exc

def calculate_signal(data):
    if len(data) < 60:
        raise ValueError("At least 60 one-minute candles are required.")
    close, high, low, opn = data["Close"], data["High"], data["Low"], data["Open"]
    ema9 = close.ewm(span=9, adjust=False).mean()
    ema21 = close.ewm(span=21, adjust=False).mean()
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    macd_signal = macd.ewm(span=9, adjust=False).mean()

    i = -1
    prev_o, prev_c = float(opn.iloc[-2]), float(close.iloc[-2])
    curr_o, curr_c = float(opn.iloc[i]), float(close.iloc[i])
    curr_h, curr_l = float(high.iloc[i]), float(low.iloc[i])
    body = abs(curr_c - curr_o)
    candle_range = max(curr_h - curr_l, 1e-10)
    lower_wick = min(curr_o, curr_c) - curr_l
    upper_wick = curr_h - max(curr_o, curr_c)
    bullish_engulf = curr_c > curr_o and prev_c < prev_o and curr_c >= prev_o and curr_o <= prev_c
    bearish_engulf = curr_c < curr_o and prev_c > prev_o and curr_c <= prev_o and curr_o >= prev_c
    bullish_pin = lower_wick / candle_range > 0.60 and body / candle_range < 0.30
    bearish_pin = upper_wick / candle_range > 0.60 and body / candle_range < 0.30
    bullish_candle = bullish_engulf or bullish_pin
    bearish_candle = bearish_engulf or bearish_pin

    price = float(close.iloc[i])
    rsi_now = float(rsi.iloc[i])
    ema_up = float(ema9.iloc[i]) > float(ema21.iloc[i]) and price > float(ema9.iloc[i])
    ema_down = float(ema9.iloc[i]) < float(ema21.iloc[i]) and price < float(ema9.iloc[i])
    macd_up = float(macd.iloc[i]) > float(macd_signal.iloc[i]) and float(macd.iloc[i]) > 0
    macd_down = float(macd.iloc[i]) < float(macd_signal.iloc[i]) and float(macd.iloc[i]) < 0

    # Use only preceding candles for local levels, avoiding look-ahead.
    support = float(low.iloc[-31:-1].min())
    resistance = float(high.iloc[-31:-1].max())
    tolerance = max(price * 0.00035, (resistance - support) * 0.08)
    near_support = abs(price - support) <= tolerance
    near_resistance = abs(price - resistance) <= tolerance

    call_checks = {
        "EMA trend": ema_up,
        "MACD momentum": macd_up,
        "RSI confirmation": 50 < rsi_now < 68,
        "Bullish candle": bullish_candle,
        "Price structure": price > support and not near_resistance,
    }
    put_checks = {
        "EMA trend": ema_down,
        "MACD momentum": macd_down,
        "RSI confirmation": 32 < rsi_now < 50,
        "Bearish candle": bearish_candle,
        "Price structure": price < resistance and not near_support,
    }
    call_score, put_score = sum(call_checks.values()), sum(put_checks.values())
    signal = "NO TRADE"
    reasons = []
    score = max(call_score, put_score)
    checks = call_checks if call_score > put_score else put_checks
    if call_score >= 4 and call_score > put_score:
        signal, checks = "CALL", call_checks
    elif put_score >= 4 and put_score > call_score:
        signal, checks = "PUT", put_checks
    else:
        reasons.append("The confirmation rules are not sufficiently aligned.")

    # A heuristic rule count, not a win probability.
    return {
        "signal": signal,
        "score": score,
        "max_score": 5,
        "checks": {k: bool(v) for k, v in checks.items()},
        "price": price,
        "rsi": round(rsi_now, 2),
        "ema9": float(ema9.iloc[i]),
        "ema21": float(ema21.iloc[i]),
        "support": support,
        "resistance": resistance,
        "candle_time": data.index[-1].isoformat(),
        "reason": reasons[0] if reasons else "Multiple technical conditions agree; confirm the price on Pocket Option before acting."
    }

@app.get("/api/health")
def health():
    return {"status": "ok", "time": datetime.now(timezone.utc).isoformat()}

@app.get("/api/signal")
def signal():
    try:
        data, cached = market_data()
        result = calculate_signal(data)
        result["pair"] = "EUR/USD"
        result["timeframe"] = "1 minute"
        result["cached_data"] = cached
        result["data_source"] = "Yahoo Finance (may be delayed)"
        return result
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception:
        raise HTTPException(status_code=503, detail="Signal analysis failed. Please retry shortly.")

@app.get("/")
def home():
    return FileResponse("static/index.html")

app.mount("/static", StaticFiles(directory="static"), name="static")
