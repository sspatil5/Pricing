import unittest

import pandas as pd

from pricing_platform.volatility import current_iv_rank, historical_volatility


class VolatilityTests(unittest.TestCase):
    def test_iv_rank(self):
        rank = current_iv_rank(pd.Series([0.10, 0.20, 0.30, 0.50]), current_iv=0.40)
        self.assertAlmostEqual(rank, 0.75)

    def test_historical_volatility_positive_for_moving_prices(self):
        prices = pd.Series([100, 101, 99, 103, 104, 102, 106])
        self.assertGreater(historical_volatility(prices), 0)


if __name__ == "__main__":
    unittest.main()
