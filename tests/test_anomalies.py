from __future__ import annotations

import pandas as pd

from src.anomalies.detect import add_quality_flags, build_top_anomalies, detect_residual_anomalies
from src.anomalies.explain import categorize_anomaly, structured_context


def test_detect_residual_anomalies_flags_large_residual():
    df = pd.DataFrame(
        {
            "period": pd.date_range("2024-01-01", periods=220, freq="h", tz="UTC"),
            "corrected_residual_mw": [100.0, -100.0] * 109 + [5_000.0, 120.0],
        }
    )

    detected = detect_residual_anomalies(
        df,
        window_hours=48,
        z_threshold=3,
        min_abs_residual_mw=1_000,
        quantile=0.95,
    )

    assert detected.loc[218, "is_anomaly"]


def test_structured_context_is_deterministic():
    row = pd.Series(
        {
            "corrected_residual_mw": 2_000,
            "solar_ramp_mw": -1_200,
            "wind_ramp_mw": 0,
            "total_interchange_mw": -1_500,
            "actual_demand_mw": 42_000,
            "official_forecast_mw": 40_000,
        }
    )

    assert categorize_anomaly(row) == "renewable_ramp_event"
    assert structured_context(row) == [
        "solar generation declining",
        "net imports increasing",
        "actual demand above official forecast",
    ]


def test_build_top_anomalies_adds_category_and_context():
    df = pd.DataFrame(
        {
            "period": pd.date_range("2024-01-01", periods=220, freq="h", tz="UTC"),
            "corrected_residual_mw": [100.0, -100.0] * 109 + [5_000.0, 120.0],
            "solar_ramp_mw": [0.0] * 218 + [-1_200.0, 0.0],
            "wind_ramp_mw": [0.0] * 220,
            "total_interchange_mw": [0.0] * 218 + [-1_500.0, 0.0],
            "actual_demand_mw": [10_000.0] * 218 + [15_000.0, 10_000.0],
            "official_forecast_mw": [10_000.0] * 220,
        }
    )

    top = build_top_anomalies(df, limit=5)

    assert len(top) == 1
    assert top["category"].iloc[0] == "renewable_ramp_event"
    assert "solar generation declining" in top["observed_grid_context"].iloc[0]


def test_add_quality_flags_marks_demand_discontinuity():
    df = pd.DataFrame(
        {
            "period": pd.date_range("2025-07-31T20:00Z", periods=3, freq="h"),
            "actual_demand_mw": [29_881.0, 11_819.0, 29_886.0],
            "net_generation_mw": [29_776.0, 27_732.0, 30_783.0],
        }
    )

    flagged = add_quality_flags(df)

    assert flagged.loc[1, "quality_flag"] == "possible_demand_data_discontinuity"
