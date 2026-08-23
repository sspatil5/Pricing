from __future__ import annotations

import numpy as np
import pandas as pd


def log_returns(prices: pd.Series) -> pd.Series:
    return np.log(prices / prices.shift(1)).dropna()


def historical_volatility(prices: pd.Series, window: int | None = None, trading_days: int = 252) -> float:
    returns = log_returns(prices.astype(float))
    if window:
        returns = returns.tail(window)
    if len(returns) < 2:
        return 0.0
    return float(returns.std(ddof=1) * np.sqrt(trading_days))


def rolling_historical_volatility(prices: pd.Series, window: int = 21, trading_days: int = 252) -> pd.Series:
    returns = log_returns(prices.astype(float))
    return returns.rolling(window).std() * np.sqrt(trading_days)


def current_iv_rank(iv_series: pd.Series, current_iv: float | None = None) -> float:
    clean = iv_series.astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    if clean.empty:
        return 0.0
    current = float(clean.iloc[-1] if current_iv is None else current_iv)
    low = float(clean.min())
    high = float(clean.max())
    if high == low:
        return 0.0
    return float(np.clip((current - low) / (high - low), 0.0, 1.0))


def iv_surface_frame(options: pd.DataFrame) -> pd.DataFrame:
    return options[["strike", "days_to_expiration", "expiration", "option_type", "implied_volatility"]].copy()


def skew_by_expiration(options: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (expiration, option_type), group in options.groupby(["expiration", "option_type"]):
        ordered = group.sort_values("strike")
        rows.append(
            {
                "expiration": expiration,
                "option_type": option_type,
                "days_to_expiration": int(ordered["days_to_expiration"].iloc[0]),
                "skew": float(ordered["implied_volatility"].iloc[0] - ordered["implied_volatility"].iloc[-1]),
            }
        )
    return pd.DataFrame(rows)
