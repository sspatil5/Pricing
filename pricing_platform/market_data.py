from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from pricing_platform.black_scholes import black_scholes_price, greeks, implied_volatility


@dataclass(frozen=True)
class MarketSnapshot:
    ticker: str
    spot: float
    options: pd.DataFrame
    price_history: pd.DataFrame
    source: str


def _time_to_expiry(expiration: str | date) -> float:
    exp_date = pd.to_datetime(expiration).date()
    days = max((exp_date - date.today()).days, 1)
    return days / 365.0


def _prepare_chain(raw: pd.DataFrame, option_type: str, ticker: str, expiration: str, spot: float, risk_free_rate: float) -> pd.DataFrame:
    chain = raw.copy()
    chain["ticker"] = ticker
    chain["expiration"] = pd.to_datetime(expiration).date()
    chain["option_type"] = option_type
    chain["bid"] = pd.to_numeric(chain.get("bid", 0.0), errors="coerce").fillna(0.0)
    chain["ask"] = pd.to_numeric(chain.get("ask", 0.0), errors="coerce").fillna(0.0)
    chain["lastPrice"] = pd.to_numeric(chain.get("lastPrice", 0.0), errors="coerce").fillna(0.0)
    chain["volume"] = pd.to_numeric(chain.get("volume", 0), errors="coerce").fillna(0).astype(int)
    chain["openInterest"] = pd.to_numeric(chain.get("openInterest", 0), errors="coerce").fillna(0).astype(int)
    chain["mid"] = np.where((chain["bid"] > 0) & (chain["ask"] > 0), (chain["bid"] + chain["ask"]) / 2.0, chain["lastPrice"])
    chain["days_to_expiration"] = max((pd.to_datetime(expiration).date() - date.today()).days, 1)
    chain["time_to_expiry"] = chain["days_to_expiration"] / 365.0

    records = []
    for row in chain.itertuples(index=False):
        iv = getattr(row, "impliedVolatility", np.nan)
        if not np.isfinite(iv) or iv <= 0:
            iv = implied_volatility(option_type, float(row.mid), spot, float(row.strike), float(row.time_to_expiry), risk_free_rate)
        model = black_scholes_price(option_type, spot, float(row.strike), float(row.time_to_expiry), risk_free_rate, float(iv))
        greek = greeks(option_type, spot, float(row.strike), float(row.time_to_expiry), risk_free_rate, float(iv))
        records.append(
            {
                "ticker": ticker,
                "expiration": pd.to_datetime(expiration).date(),
                "days_to_expiration": int(row.days_to_expiration),
                "time_to_expiry": float(row.time_to_expiry),
                "option_type": option_type,
                "strike": float(row.strike),
                "bid": float(row.bid),
                "ask": float(row.ask),
                "mid": float(row.mid),
                "last_price": float(row.lastPrice),
                "volume": int(row.volume),
                "open_interest": int(row.openInterest),
                "implied_volatility": float(iv),
                "model_price": model,
                "delta": greek.delta,
                "gamma": greek.gamma,
                "vega": greek.vega,
                "theta": greek.theta,
                "rho": greek.rho,
            }
        )
    return pd.DataFrame.from_records(records)


def _live_snapshot(ticker: str, max_expirations: int, risk_free_rate: float) -> MarketSnapshot:
    import yfinance as yf

    yf_ticker = yf.Ticker(ticker)
    history = yf_ticker.history(period="1y", auto_adjust=True)
    if history.empty:
        raise RuntimeError("empty price history")
    spot = float(history["Close"].iloc[-1])
    price_history = history.reset_index()[["Date", "Close"]].rename(columns={"Date": "date", "Close": "close"})
    price_history["date"] = pd.to_datetime(price_history["date"]).dt.date

    frames = []
    for expiration in list(yf_ticker.options)[:max_expirations]:
        option_chain = yf_ticker.option_chain(expiration)
        frames.append(_prepare_chain(option_chain.calls, "call", ticker, expiration, spot, risk_free_rate))
        frames.append(_prepare_chain(option_chain.puts, "put", ticker, expiration, spot, risk_free_rate))
    options = pd.concat(frames, ignore_index=True)
    return MarketSnapshot(ticker=ticker, spot=spot, options=options, price_history=price_history, source="yfinance")


def _sample_price_history(spot: float) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    days = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=252)
    drift = 0.00035
    vol = 0.018
    returns = rng.normal(drift, vol, len(days))
    prices = spot * np.exp(np.cumsum(returns) - np.cumsum(returns)[-1])
    return pd.DataFrame({"date": days.date, "close": prices})


def _sample_snapshot(ticker: str, max_expirations: int, risk_free_rate: float) -> MarketSnapshot:
    spot = 245.32 if ticker.upper() == "AAPL" else 180.0 + (sum(map(ord, ticker.upper())) % 90)
    price_history = _sample_price_history(spot)
    expirations = [date.today() + timedelta(days=days) for days in (21, 45, 75, 120, 180, 270)[:max_expirations]]
    strikes = np.round(np.linspace(spot * 0.75, spot * 1.25, 19), 2)
    rng = np.random.default_rng(11)
    records = []

    for expiration in expirations:
        t = _time_to_expiry(expiration)
        dte = int(t * 365)
        for strike in strikes:
            moneyness = strike / spot - 1.0
            base_iv = 0.24 + 0.08 * np.sqrt(t) + 0.35 * max(-moneyness, 0) + 0.12 * abs(moneyness)
            for option_type in ("call", "put"):
                iv = max(0.08, base_iv + rng.normal(0, 0.012))
                fair = black_scholes_price(option_type, spot, strike, t, risk_free_rate, iv)
                edge = rng.normal(0, 0.18)
                mid = max(0.02, fair + edge)
                spread = max(0.04, mid * 0.025)
                greek = greeks(option_type, spot, strike, t, risk_free_rate, iv)
                records.append(
                    {
                        "ticker": ticker.upper(),
                        "expiration": expiration,
                        "days_to_expiration": dte,
                        "time_to_expiry": t,
                        "option_type": option_type,
                        "strike": float(strike),
                        "bid": round(max(0.01, mid - spread / 2), 2),
                        "ask": round(mid + spread / 2, 2),
                        "mid": round(mid, 2),
                        "last_price": round(mid + rng.normal(0, spread / 3), 2),
                        "volume": int(rng.integers(5, 2500)),
                        "open_interest": int(rng.integers(25, 15000)),
                        "implied_volatility": iv,
                        "model_price": fair,
                        "delta": greek.delta,
                        "gamma": greek.gamma,
                        "vega": greek.vega,
                        "theta": greek.theta,
                        "rho": greek.rho,
                    }
                )

    return MarketSnapshot(
        ticker=ticker.upper(),
        spot=spot,
        options=pd.DataFrame.from_records(records),
        price_history=price_history,
        source="sample",
    )


def get_market_snapshot(ticker: str, max_expirations: int = 4, risk_free_rate: float = 0.045) -> MarketSnapshot:
    ticker = ticker.upper().strip()
    try:
        return _live_snapshot(ticker, max_expirations, risk_free_rate)
    except Exception:
        return _sample_snapshot(ticker, max_expirations, risk_free_rate)
