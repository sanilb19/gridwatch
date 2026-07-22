"""Leakage-aware feature construction for residual demand forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd


FORECAST_SAFE_FEATURES = [
    "official_forecast_mw",
    "hour",
    "day_of_week",
    "is_weekend",
    "month",
    "day_of_year",
    "hour_sin",
    "hour_cos",
    "year_sin",
    "year_cos",
    "demand_lag_1h",
    "demand_lag_2h",
    "demand_lag_24h",
    "demand_lag_48h",
    "demand_lag_168h",
    "demand_roll_mean_24h",
    "demand_roll_std_24h",
    "demand_roll_mean_168h",
    "forecast_minus_demand_24h",
]

OBSERVED_AFTER_HOUR_COLUMNS = [
    "actual_demand_mw",
    "net_generation_mw",
    "total_interchange_mw",
    "solar_mw",
    "wind_mw",
    "natural_gas_mw",
    "hydro_mw",
]


def add_calendar_features(df: pd.DataFrame, timestamp_col: str = "period") -> pd.DataFrame:
    work = df.copy()
    ts = pd.to_datetime(work[timestamp_col], utc=True)
    work["hour"] = ts.dt.hour
    work["day_of_week"] = ts.dt.dayofweek
    work["is_weekend"] = work["day_of_week"].isin([5, 6]).astype(int)
    work["month"] = ts.dt.month
    work["day_of_year"] = ts.dt.dayofyear
    work["hour_sin"] = np.sin(2 * np.pi * work["hour"] / 24)
    work["hour_cos"] = np.cos(2 * np.pi * work["hour"] / 24)
    work["year_sin"] = np.sin(2 * np.pi * work["day_of_year"] / 366)
    work["year_cos"] = np.cos(2 * np.pi * work["day_of_year"] / 366)
    return work


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    work = df.sort_values("period").copy()
    for lag in (1, 2, 24, 48, 168):
        work[f"demand_lag_{lag}h"] = work["actual_demand_mw"].shift(lag)

    shifted = work["actual_demand_mw"].shift(1)
    work["demand_roll_mean_24h"] = shifted.rolling(24, min_periods=18).mean()
    work["demand_roll_std_24h"] = shifted.rolling(24, min_periods=18).std()
    work["demand_roll_mean_168h"] = shifted.rolling(168, min_periods=120).mean()
    work["forecast_minus_demand_24h"] = work["official_forecast_mw"] - work["demand_lag_24h"]
    return work


def build_model_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Create residual target and forecast-safe model features.

    Input must be hourly-grain with `actual_demand_mw` and `official_forecast_mw`.
    """

    required = {"period", "actual_demand_mw", "official_forecast_mw"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    work = add_lag_features(add_calendar_features(df))
    work["forecast_error_mw"] = work["actual_demand_mw"] - work["official_forecast_mw"]
    return work


def forecast_feature_columns(df: pd.DataFrame) -> list[str]:
    return [col for col in FORECAST_SAFE_FEATURES if col in df.columns]


def assert_no_observed_after_hour_features(feature_columns: list[str]) -> None:
    forbidden = sorted(set(feature_columns).intersection(OBSERVED_AFTER_HOUR_COLUMNS))
    if forbidden:
        raise ValueError(f"Forecast feature set includes future-observed columns: {forbidden}")

