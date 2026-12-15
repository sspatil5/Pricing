import unittest

import numpy as np
import pandas as pd

from pricing_platform.backtesting import _max_drawdown, backtest_straddle_rules


def deterministic_price_history(spot: float = 245.32) -> pd.DataFrame:
    """Return a repeatable one-year fixture that never requires market access."""
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2025-01-02", periods=252)
    log_returns = rng.normal(0.00035, 0.018, len(dates))
    prices = spot * np.exp(np.cumsum(log_returns) - np.cumsum(log_returns)[-1])
    return pd.DataFrame({"date": dates.date, "close": prices})


class BacktestingTests(unittest.TestCase):
    def setUp(self):
        self.history = deterministic_price_history()
        self.result = backtest_straddle_rules(self.history)

    def test_backtest_metrics_match_trade_ledger(self):
        """Verify every reported metric against the underlying trade ledger."""
        trades = self.result.trades
        self.assertFalse(trades.empty)

        expected_total_pnl = float(trades["pnl"].sum())
        decision_dates = self.history.iloc[
            range(21, len(self.history) - 5, 5)
        ]["date"]
        pnl_by_entry = trades.set_index("entry_date")["pnl"]
        period_pnl = decision_dates.map(pnl_by_entry).fillna(0.0)
        expected_sharpe = float(
            period_pnl.mean() / period_pnl.std(ddof=1) * np.sqrt(252 / 5)
        )
        equity_from_start = pd.concat(
            [pd.Series([0.0]), trades["pnl"].cumsum()], ignore_index=True
        )
        expected_drawdown = float(
            (equity_from_start - equity_from_start.cummax()).min()
        )
        expected_win_rate = float((trades["pnl"] > 0).mean())

        self.assertAlmostEqual(self.result.metrics.total_pnl, expected_total_pnl)
        self.assertAlmostEqual(self.result.metrics.sharpe, expected_sharpe)
        self.assertAlmostEqual(self.result.metrics.max_drawdown, expected_drawdown)
        self.assertAlmostEqual(self.result.metrics.win_rate, expected_win_rate)

    def test_print_backtest_metrics(self):
        """Print metrics for diagnostics, not as an investment-performance claim."""
        metrics = self.result.metrics
        report = (
            "\nBACKTEST SANITY CHECK (synthetic fixture; not strategy performance)\n"
            f"  Observations: {len(self.history):,}\n"
            f"  Trades:       {len(self.result.trades):,}\n"
            f"  Total P&L:    ${metrics.total_pnl:,.2f}\n"
            f"  Sharpe ratio: {metrics.sharpe:.2f}\n"
            f"  Max drawdown: ${metrics.max_drawdown:,.2f}\n"
            f"  Win rate:     {metrics.win_rate:.1%}\n"
            "  WARNING: Synthetic in-sample output; do not cite on a resume."
        )
        print(report)

        self.assertTrue(np.isfinite(metrics.sharpe))
        self.assertGreaterEqual(metrics.win_rate, 0.0)
        self.assertLessEqual(metrics.win_rate, 1.0)
        self.assertLessEqual(metrics.max_drawdown, 0.0)

    def test_no_signals_returns_zero_metrics(self):
        result = backtest_straddle_rules(
            self.history,
            high_threshold=1.1,
            low_threshold=-0.1,
        )

        self.assertTrue(result.trades.empty)
        self.assertEqual(result.metrics.total_pnl, 0.0)
        self.assertEqual(result.metrics.sharpe, 0.0)
        self.assertEqual(result.metrics.max_drawdown, 0.0)
        self.assertEqual(result.metrics.win_rate, 0.0)

    def test_opening_loss_counts_toward_drawdown(self):
        self.assertEqual(_max_drawdown(pd.Series([-100.0, -25.0, 50.0])), -100.0)


if __name__ == "__main__":
    unittest.main()
