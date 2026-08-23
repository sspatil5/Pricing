from __future__ import annotations

from datetime import datetime

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from pricing_platform.backtesting import backtest_straddle_rules
from pricing_platform.market_data import get_market_snapshot
from pricing_platform.scanner import scan_mispricing
from pricing_platform.volatility import current_iv_rank, historical_volatility


st.set_page_config(
    page_title="Options Pricing & Volatility Platform",
    layout="wide",
)


@st.cache_data(ttl=900, show_spinner=False)
def load_snapshot(ticker: str, expirations: int, risk_free_rate: float):
    return get_market_snapshot(ticker, max_expirations=expirations, risk_free_rate=risk_free_rate)


def metric_percent(label: str, value: float) -> None:
    st.metric(label, f"{value * 100:.2f}%")


def print_resume_metrics(snapshot, risk_free_rate: float) -> None:
    options = snapshot.options
    history = snapshot.price_history
    hv = historical_volatility(history["close"])
    current_iv = float(options["implied_volatility"].median())
    iv_rank = current_iv_rank(options["implied_volatility"], current_iv)
    spread = (options["ask"] - options["bid"]).clip(lower=0)
    pricing_calculations = len(options)
    greek_values = pricing_calculations * 5

    print("\n========== RESUME_METRICS: OPTIONS PRICING PLATFORM ==========")
    print(f"RESUME_METRIC generated_at={datetime.now().isoformat(timespec='seconds')}")
    print(f"RESUME_METRIC ticker={snapshot.ticker} data_source={snapshot.source} spot=${snapshot.spot:,.2f}")
    print(f"RESUME_METRIC options_contracts_analyzed={len(options):,}")
    print(f"RESUME_METRIC expirations_loaded={options['expiration'].nunique():,}")
    print(f"RESUME_METRIC strike_levels_loaded={options['strike'].nunique():,}")
    print(f"RESUME_METRIC price_history_points={len(history):,}")
    print(f"RESUME_METRIC pricing_model_runs={pricing_calculations:,}")
    print(f"RESUME_METRIC greek_values_computed={greek_values:,} delta_gamma_vega_theta_rho")
    print(f"RESUME_METRIC median_implied_volatility={current_iv * 100:.2f}%")
    print(f"RESUME_METRIC historical_volatility={hv * 100:.2f}%")
    print(f"RESUME_METRIC current_iv_rank={iv_rank * 100:.1f}")
    print(f"RESUME_METRIC implied_volatility_range={options['implied_volatility'].min() * 100:.2f}%..{options['implied_volatility'].max() * 100:.2f}%")
    print(f"RESUME_METRIC total_option_volume={int(options['volume'].sum()):,}")
    print(f"RESUME_METRIC total_open_interest={int(options['open_interest'].sum()):,}")
    print(f"RESUME_METRIC average_bid_ask_spread=${spread.mean():.2f}")
    print(f"RESUME_METRIC dashboard_views=6 overview_chain_greeks_surface_scanner_backtesting")
    print(f"RESUME_METRIC risk_free_rate_input={risk_free_rate * 100:.2f}%")
    print("RESUME_METRIC implemented_features=live_data_ingestion,offline_fallback,black_scholes,iv_solver,greeks,vol_surface,mispricing_scanner,straddle_backtest")
    print("==============================================================\n")


def render_overview(snapshot, risk_free_rate: float) -> None:
    options = snapshot.options
    hv = historical_volatility(snapshot.price_history["close"])
    current_iv = float(options["implied_volatility"].median())
    iv_rank = current_iv_rank(options["implied_volatility"], current_iv)

    cols = st.columns(5)
    cols[0].metric("Ticker", snapshot.ticker)
    cols[1].metric("Spot", f"${snapshot.spot:.2f}")
    cols[2].metric("Risk-Free", f"{risk_free_rate * 100:.2f}%")
    cols[3].metric("Expirations", options["expiration"].nunique())
    cols[4].metric("Contracts", f"{len(options):,}")

    cols = st.columns(3)
    with cols[0]:
        metric_percent("Historical Vol", hv)
    with cols[1]:
        metric_percent("Median IV", current_iv)
    with cols[2]:
        st.metric("IV Rank", f"{iv_rank * 100:.1f}")

    price_chart = px.line(snapshot.price_history, x="date", y="close", title="Underlying Price")
    price_chart.update_layout(height=340, margin=dict(l=20, r=20, t=50, b=20))
    st.plotly_chart(price_chart, width="stretch")

    iv_by_exp = (
        options.groupby("expiration", as_index=False)
        .agg(days_to_expiration=("days_to_expiration", "first"), implied_volatility=("implied_volatility", "median"))
        .sort_values("days_to_expiration")
    )
    term_chart = px.line(
        iv_by_exp,
        x="days_to_expiration",
        y="implied_volatility",
        markers=True,
        title="IV Term Structure",
    )
    term_chart.update_yaxes(tickformat=".0%")
    term_chart.update_layout(height=340, margin=dict(l=20, r=20, t=50, b=20))
    st.plotly_chart(term_chart, width="stretch")


def render_chain(options: pd.DataFrame) -> None:
    expiries = list(options["expiration"].astype(str).sort_values().unique())
    expiry = st.selectbox("Expiration", expiries)
    side = st.segmented_control("Type", ["call", "put"], default="call")
    filtered = options[(options["expiration"].astype(str) == expiry) & (options["option_type"] == side)].copy()
    display = filtered[
        [
            "strike",
            "bid",
            "ask",
            "mid",
            "last_price",
            "volume",
            "open_interest",
            "implied_volatility",
            "delta",
            "gamma",
            "vega",
            "theta",
            "rho",
        ]
    ].sort_values("strike")
    st.dataframe(
        display,
        width="stretch",
        hide_index=True,
        column_config={
            "implied_volatility": st.column_config.NumberColumn("IV", format="%.2f"),
            "delta": st.column_config.NumberColumn("Delta", format="%.3f"),
            "gamma": st.column_config.NumberColumn("Gamma", format="%.4f"),
            "vega": st.column_config.NumberColumn("Vega", format="%.3f"),
            "theta": st.column_config.NumberColumn("Theta", format="%.3f"),
            "rho": st.column_config.NumberColumn("Rho", format="%.3f"),
        },
    )


def render_greeks(options: pd.DataFrame) -> None:
    expiry = st.selectbox("Greek Expiration", list(options["expiration"].astype(str).sort_values().unique()))
    side = st.segmented_control("Greek Type", ["call", "put"], default="call")
    greek = st.selectbox("Greek", ["delta", "gamma", "vega", "theta", "rho"], index=0)
    filtered = options[(options["expiration"].astype(str) == expiry) & (options["option_type"] == side)].sort_values("strike")
    chart = px.line(filtered, x="strike", y=greek, markers=True, title=f"{greek.title()} by Strike")
    chart.update_layout(height=500, margin=dict(l=20, r=20, t=50, b=30))
    st.plotly_chart(chart, width="stretch")

    table = filtered[["strike", "implied_volatility", "delta", "gamma", "vega", "theta", "rho"]]
    st.dataframe(table, width="stretch", hide_index=True)


def render_surface(options: pd.DataFrame) -> None:
    side = st.segmented_control("Surface Type", ["call", "put"], default="call")
    filtered = options[options["option_type"] == side]
    fig = go.Figure(
        data=[
            go.Mesh3d(
                x=filtered["strike"],
                y=filtered["days_to_expiration"],
                z=filtered["implied_volatility"],
                intensity=filtered["implied_volatility"],
                colorscale="Viridis",
                opacity=0.86,
            )
        ]
    )
    fig.update_layout(
        title="Implied Volatility Surface",
        height=650,
        margin=dict(l=0, r=0, t=50, b=0),
        scene=dict(
            xaxis_title="Strike",
            yaxis_title="Days",
            zaxis_title="IV",
            zaxis_tickformat=".0%",
        ),
    )
    st.plotly_chart(fig, width="stretch")

    skew = (
        filtered.groupby(["expiration", "days_to_expiration"], as_index=False)
        .apply(lambda df: pd.Series({"skew": df.sort_values("strike")["implied_volatility"].iloc[0] - df.sort_values("strike")["implied_volatility"].iloc[-1]}))
        .reset_index(drop=True)
    )
    skew_chart = px.bar(skew, x="days_to_expiration", y="skew", title="Put/Call Wing Skew Proxy")
    skew_chart.update_yaxes(tickformat=".0%")
    st.plotly_chart(skew_chart, width="stretch")


def render_scanner(options: pd.DataFrame, spot: float, risk_free_rate: float) -> None:
    threshold = st.slider("Minimum Difference", min_value=0.0, max_value=5.0, value=0.25, step=0.05)
    scan = scan_mispricing(options, spot=spot, risk_free_rate=risk_free_rate, min_abs_difference=threshold)
    if scan.empty:
        print(f"RESUME_METRIC scanner_threshold=${threshold:.2f} scanner_hits=0")
    else:
        print(f"RESUME_METRIC scanner_threshold=${threshold:.2f} scanner_hits={len(scan):,}")
        print(f"RESUME_METRIC largest_absolute_mispricing=${scan['mispricing'].abs().max():.2f}")
        print(f"RESUME_METRIC average_absolute_mispricing=${scan['mispricing'].abs().mean():.2f}")
        print(f"RESUME_METRIC market_expensive_signals={(scan['signal'] == 'market expensive').sum():,}")
        print(f"RESUME_METRIC market_cheap_signals={(scan['signal'] == 'market cheap').sum():,}")
    st.dataframe(
        scan[
            [
                "ticker",
                "option_type",
                "expiration",
                "strike",
                "mid",
                "model_price",
                "mispricing",
                "mispricing_pct",
                "signal",
                "implied_volatility",
            ]
        ],
        width="stretch",
        hide_index=True,
    )


def render_backtest(snapshot) -> None:
    iv_high = st.slider("Sell Straddle IV Rank", 50, 100, 80, 5)
    iv_low = st.slider("Buy Straddle IV Rank", 0, 50, 20, 5)
    result = backtest_straddle_rules(snapshot.price_history, high_threshold=iv_high / 100, low_threshold=iv_low / 100)
    print(f"RESUME_METRIC backtest_price_history_points={len(snapshot.price_history):,}")
    print(f"RESUME_METRIC backtest_trades_generated={len(result.trades):,}")
    print(f"RESUME_METRIC backtest_total_pnl=${result.metrics.total_pnl:,.2f}")
    print(f"RESUME_METRIC backtest_sharpe={result.metrics.sharpe:.2f}")
    print(f"RESUME_METRIC backtest_max_drawdown=${result.metrics.max_drawdown:,.2f}")
    print(f"RESUME_METRIC backtest_win_rate={result.metrics.win_rate * 100:.1f}%")

    cols = st.columns(4)
    cols[0].metric("Total PnL", f"${result.metrics.total_pnl:,.2f}")
    cols[1].metric("Sharpe", f"{result.metrics.sharpe:.2f}")
    cols[2].metric("Max Drawdown", f"${result.metrics.max_drawdown:,.2f}")
    cols[3].metric("Win Rate", f"{result.metrics.win_rate * 100:.1f}%")

    equity_chart = px.line(result.equity_curve, x="date", y="equity", title="Equity Curve")
    equity_chart.update_layout(height=420, margin=dict(l=20, r=20, t=50, b=30))
    st.plotly_chart(equity_chart, width="stretch")
    st.dataframe(result.trades, width="stretch", hide_index=True)


def main() -> None:
    st.title("Options Pricing & Volatility Trading Platform")

    with st.sidebar:
        ticker = st.text_input("Ticker", value="AAPL").upper().strip() or "AAPL"
        expirations = st.slider("Expirations", 1, 6, 4)
        risk_free_rate = st.number_input("Risk-Free Rate", min_value=0.0, max_value=0.15, value=0.045, step=0.0025, format="%.4f")

    snapshot = load_snapshot(ticker, expirations, risk_free_rate)
    print_resume_metrics(snapshot, risk_free_rate)
    if snapshot.source != "yfinance":
        st.info(f"Using {snapshot.source} data for {snapshot.ticker}.")

    tabs = st.tabs(["Overview", "Options Chain", "Greeks", "Vol Surface", "Mispricing Scanner", "Backtesting"])
    with tabs[0]:
        render_overview(snapshot, risk_free_rate)
    with tabs[1]:
        render_chain(snapshot.options)
    with tabs[2]:
        render_greeks(snapshot.options)
    with tabs[3]:
        render_surface(snapshot.options)
    with tabs[4]:
        render_scanner(snapshot.options, snapshot.spot, risk_free_rate)
    with tabs[5]:
        render_backtest(snapshot)


if __name__ == "__main__":
    main()
