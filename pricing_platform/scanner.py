from __future__ import annotations

import numpy as np
import pandas as pd

from pricing_platform.black_scholes import black_scholes_price


def scan_mispricing(
    options: pd.DataFrame,
    spot: float,
    risk_free_rate: float,
    min_abs_difference: float = 0.25,
) -> pd.DataFrame:
    scan = options.copy()
    scan["model_price"] = [
        black_scholes_price(
            row.option_type,
            spot,
            float(row.strike),
            float(row.time_to_expiry),
            risk_free_rate,
            float(row.implied_volatility),
        )
        for row in scan.itertuples(index=False)
    ]
    scan["mispricing"] = scan["mid"] - scan["model_price"]
    scan["mispricing_pct"] = np.where(scan["model_price"].abs() > 0.01, scan["mispricing"] / scan["model_price"], 0.0)
    scan["signal"] = np.where(scan["mispricing"] > 0, "market expensive", "market cheap")
    scan = scan[scan["mispricing"].abs() >= min_abs_difference]
    return scan.sort_values("mispricing", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)
