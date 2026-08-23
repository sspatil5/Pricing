import unittest

from pricing_platform.black_scholes import black_scholes_price, greeks, implied_volatility


class BlackScholesTests(unittest.TestCase):
    def test_call_and_put_prices_match_reference_values(self):
        call = black_scholes_price("call", 100, 100, 1, 0.05, 0.20)
        put = black_scholes_price("put", 100, 100, 1, 0.05, 0.20)

        self.assertAlmostEqual(call, 10.4506, places=4)
        self.assertAlmostEqual(put, 5.5735, places=4)

    def test_put_call_parity(self):
        spot = 110
        strike = 105
        time = 0.75
        rate = 0.04
        vol = 0.32
        call = black_scholes_price("call", spot, strike, time, rate, vol)
        put = black_scholes_price("put", spot, strike, time, rate, vol)

        parity_left = call - put
        parity_right = spot - strike * __import__("math").exp(-rate * time)
        self.assertAlmostEqual(parity_left, parity_right, places=8)

    def test_implied_volatility_recovers_input_volatility(self):
        market_price = black_scholes_price("call", 100, 105, 0.5, 0.03, 0.28)
        iv = implied_volatility("call", market_price, 100, 105, 0.5, 0.03)

        self.assertAlmostEqual(iv, 0.28, places=5)

    def test_greeks_are_reasonable_for_atm_call(self):
        values = greeks("call", 100, 100, 1, 0.05, 0.20)

        self.assertGreater(values.delta, 0.5)
        self.assertGreater(values.gamma, 0)
        self.assertGreater(values.vega, 0)
        self.assertLess(values.theta, 0)
        self.assertGreater(values.rho, 0)


if __name__ == "__main__":
    unittest.main()
