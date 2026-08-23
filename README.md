# Options Pricing & Volatility Trading Platform

A Streamlit research dashboard for options pricing, implied volatility analytics,
mispricing scans, and simple volatility strategy backtests.

## What It Includes

- Live options-chain ingestion through `yfinance`, with deterministic sample data fallback
- Black-Scholes call/put pricing implemented from scratch
- Greeks: delta, gamma, vega, theta, rho
- Implied volatility solver using bisection
- Historical volatility, IV rank, skew, and volatility surface analytics
- Mispricing scanner comparing market mid prices with model values
- Rule-based straddle backtests for high/low IV-rank regimes
- Streamlit dashboard with Overview, Options Chain, Greeks, Vol Surface, Scanner, and Backtesting tabs

## Quickstart

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

If `yfinance` cannot fetch live data, the app automatically uses generated sample
data so the platform remains explorable offline.

## Test

```bash
python3 -m unittest discover tests
```

## Notes

This is a research and education project, not trading advice. The pricing model
uses simplifying assumptions such as constant rates, no dividends, and European
exercise.
