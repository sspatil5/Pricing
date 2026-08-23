from __future__ import annotations

from dataclasses import dataclass
from math import erf, exp, log, pi, sqrt


SQRT_2 = sqrt(2.0)
SQRT_2PI = sqrt(2.0 * pi)


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + erf(x / SQRT_2))


def normal_pdf(x: float) -> float:
    return exp(-0.5 * x * x) / SQRT_2PI


def _validate_inputs(spot: float, strike: float, time_to_expiry: float, volatility: float) -> None:
    if spot <= 0:
        raise ValueError("spot must be positive")
    if strike <= 0:
        raise ValueError("strike must be positive")
    if time_to_expiry < 0:
        raise ValueError("time_to_expiry cannot be negative")
    if volatility < 0:
        raise ValueError("volatility cannot be negative")


def d1(spot: float, strike: float, time_to_expiry: float, risk_free_rate: float, volatility: float) -> float:
    _validate_inputs(spot, strike, time_to_expiry, volatility)
    if time_to_expiry == 0 or volatility == 0:
        return float("inf") if spot > strike else float("-inf")
    numerator = log(spot / strike) + (risk_free_rate + 0.5 * volatility * volatility) * time_to_expiry
    denominator = volatility * sqrt(time_to_expiry)
    return numerator / denominator


def d2(spot: float, strike: float, time_to_expiry: float, risk_free_rate: float, volatility: float) -> float:
    return d1(spot, strike, time_to_expiry, risk_free_rate, volatility) - volatility * sqrt(time_to_expiry)


def black_scholes_price(
    option_type: str,
    spot: float,
    strike: float,
    time_to_expiry: float,
    risk_free_rate: float,
    volatility: float,
) -> float:
    option_type = option_type.lower()
    _validate_inputs(spot, strike, time_to_expiry, volatility)

    if time_to_expiry == 0:
        return max(spot - strike, 0.0) if option_type == "call" else max(strike - spot, 0.0)

    if volatility == 0:
        discounted_strike = strike * exp(-risk_free_rate * time_to_expiry)
        return max(spot - discounted_strike, 0.0) if option_type == "call" else max(discounted_strike - spot, 0.0)

    first = d1(spot, strike, time_to_expiry, risk_free_rate, volatility)
    second = first - volatility * sqrt(time_to_expiry)
    discounted_strike = strike * exp(-risk_free_rate * time_to_expiry)

    if option_type == "call":
        return spot * normal_cdf(first) - discounted_strike * normal_cdf(second)
    if option_type == "put":
        return discounted_strike * normal_cdf(-second) - spot * normal_cdf(-first)
    raise ValueError("option_type must be 'call' or 'put'")


@dataclass(frozen=True)
class Greeks:
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float


def greeks(
    option_type: str,
    spot: float,
    strike: float,
    time_to_expiry: float,
    risk_free_rate: float,
    volatility: float,
) -> Greeks:
    option_type = option_type.lower()
    _validate_inputs(spot, strike, time_to_expiry, volatility)
    if time_to_expiry == 0 or volatility == 0:
        return Greeks(delta=0.0, gamma=0.0, vega=0.0, theta=0.0, rho=0.0)

    first = d1(spot, strike, time_to_expiry, risk_free_rate, volatility)
    second = d2(spot, strike, time_to_expiry, risk_free_rate, volatility)
    pdf = normal_pdf(first)
    discounted = exp(-risk_free_rate * time_to_expiry)
    sqrt_t = sqrt(time_to_expiry)

    gamma = pdf / (spot * volatility * sqrt_t)
    vega = spot * pdf * sqrt_t / 100.0

    if option_type == "call":
        delta = normal_cdf(first)
        theta_annual = -spot * pdf * volatility / (2.0 * sqrt_t) - risk_free_rate * strike * discounted * normal_cdf(second)
        rho = strike * time_to_expiry * discounted * normal_cdf(second) / 100.0
    elif option_type == "put":
        delta = normal_cdf(first) - 1.0
        theta_annual = -spot * pdf * volatility / (2.0 * sqrt_t) + risk_free_rate * strike * discounted * normal_cdf(-second)
        rho = -strike * time_to_expiry * discounted * normal_cdf(-second) / 100.0
    else:
        raise ValueError("option_type must be 'call' or 'put'")

    return Greeks(delta=delta, gamma=gamma, vega=vega, theta=theta_annual / 365.0, rho=rho)


def implied_volatility(
    option_type: str,
    market_price: float,
    spot: float,
    strike: float,
    time_to_expiry: float,
    risk_free_rate: float,
    lower: float = 1e-4,
    upper: float = 5.0,
    tolerance: float = 1e-6,
    max_iterations: int = 120,
) -> float:
    if market_price <= 0 or time_to_expiry <= 0:
        return 0.0

    low = lower
    high = upper
    low_price = black_scholes_price(option_type, spot, strike, time_to_expiry, risk_free_rate, low)
    high_price = black_scholes_price(option_type, spot, strike, time_to_expiry, risk_free_rate, high)

    if market_price <= low_price:
        return low
    if market_price >= high_price:
        return high

    for _ in range(max_iterations):
        mid = (low + high) / 2.0
        price = black_scholes_price(option_type, spot, strike, time_to_expiry, risk_free_rate, mid)
        if abs(price - market_price) < tolerance:
            return mid
        if price > market_price:
            high = mid
        else:
            low = mid
    return (low + high) / 2.0
