from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from pricing_platform.volatility import current_iv_rank, rolling_historical_volatility


@dataclass(frozen=True)
class BacktestMetrics:
    total_pnl: float
    sharpe: float
    max_drawdown: float
    win_rate: float


@dataclass(frozen=True)
class BacktestResult:
    trades: pd.DataFrame
    equity_curve: pd.DataFrame
    metrics: BacktestMetrics


def _max_drawdown(equity: pd.Series) -> float:
    # Include the initial flat equity so an opening loss counts as drawdown.
    equity_from_start = pd.concat([pd.Series([0.0]), equity], ignore_index=True)
    running_max = equity_from_start.cummax()
    drawdown = equity_from_start - running_max
    return float(drawdown.min())


def backtest_straddle_rules(
    price_history: pd.DataFrame,
    high_threshold: float = 0.80,
    low_threshold: float = 0.20,
    holding_days: int = 5,
    notional: float = 10_000.0,
) -> BacktestResult:
    prices = price_history[["date", "close"]].copy().reset_index(drop=True)
    hv = rolling_historical_volatility(prices["close"], window=21).reindex(prices.index).ffill()
    prices["iv_proxy"] = (hv * 1.25).fillna(hv.median()).fillna(0.25)
    prices["iv_rank"] = prices["iv_proxy"].rolling(126, min_periods=21).apply(lambda values: current_iv_rank(pd.Series(values)), raw=False)
    prices["iv_rank"] = prices["iv_rank"].fillna(0.5)
    prices["next_return"] = prices["close"].pct_change(holding_days).shift(-holding_days)
    prices["realized_move"] = prices["next_return"].abs().fillna(0.0)
    prices["premium_proxy"] = prices["iv_proxy"] * np.sqrt(holding_days / 252.0)

    trades = []
    # Include inactive decision periods in the return series. Excluding them
    # overstates Sharpe by pretending the strategy is invested continuously.
    period_pnls = []
    for idx in range(21, len(prices) - holding_days, holding_days):
        row = prices.iloc[idx]
        if row.iv_rank >= high_threshold:
            direction = "sell straddle"
            pnl = (row.premium_proxy - row.realized_move) * notional
        elif row.iv_rank <= low_threshold:
            direction = "buy straddle"
            pnl = (row.realized_move - row.premium_proxy) * notional
        else:
            period_pnls.append(0.0)
            continue
        period_pnls.append(float(pnl))
        trades.append(
            {
                "entry_date": row.date,
                "exit_date": prices.iloc[idx + holding_days].date,
                "strategy": direction,
                "entry_price": float(row.close),
                "iv_rank": float(row.iv_rank),
                "premium_proxy": float(row.premium_proxy),
                "realized_move": float(row.realized_move),
                "pnl": float(pnl),
            }
        )

    trades_df = pd.DataFrame(trades)
    if trades_df.empty:
        equity_curve = pd.DataFrame({"date": prices["date"], "equity": 0.0})
        metrics = BacktestMetrics(total_pnl=0.0, sharpe=0.0, max_drawdown=0.0, win_rate=0.0)
        return BacktestResult(trades=trades_df, equity_curve=equity_curve, metrics=metrics)

    trades_df["equity"] = trades_df["pnl"].cumsum()
    equity_curve = trades_df.rename(columns={"exit_date": "date"})[["date", "equity"]]
    period_pnl = pd.Series(period_pnls, dtype=float)
    pnl_std = period_pnl.std(ddof=1)
    sharpe = 0.0 if pnl_std == 0 or np.isnan(pnl_std) else float(period_pnl.mean() / pnl_std * np.sqrt(252 / holding_days))
    metrics = BacktestMetrics(
        total_pnl=float(trades_df["pnl"].sum()),
        sharpe=sharpe,
        max_drawdown=_max_drawdown(trades_df["equity"]),
        win_rate=float((trades_df["pnl"] > 0).mean()),
    )
    return BacktestResult(trades=trades_df, equity_curve=equity_curve, metrics=metrics)
