"""Deterministic anomaly context generation."""

from __future__ import annotations

import pandas as pd


def categorize_anomaly(row: pd.Series) -> str:
    residual = row.get("corrected_residual_mw", 0)
    solar_ramp = row.get("solar_ramp_mw", 0)
    wind_ramp = row.get("wind_ramp_mw", 0)
    interchange = row.get("total_interchange_mw")

    if abs(solar_ramp) >= 1_000 or abs(wind_ramp) >= 750:
        return "renewable_ramp_event"
    if pd.notna(interchange) and abs(interchange) >= 5_000:
        return "import_dependence_event"
    if residual > 0:
        return "demand_spike"
    return "demand_drop"


def structured_context(row: pd.Series) -> list[str]:
    context = []
    if row.get("solar_ramp_mw", 0) < -500:
        context.append("solar generation declining")
    if row.get("wind_ramp_mw", 0) < -300:
        context.append("wind generation declining")
    if row.get("total_interchange_mw", 0) < -1_000:
        context.append("net imports increasing")
    if row.get("actual_demand_mw", 0) > row.get("official_forecast_mw", 0):
        context.append("actual demand above official forecast")
    return context

