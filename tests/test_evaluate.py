from __future__ import annotations

import pandas as pd

from src.models.evaluate import (
    build_performance_breakdowns,
    forecast_comparison_metrics,
    max_consecutive_true,
    operational_risk_metrics,
)


def test_forecast_comparison_metrics_reports_improvement():
    df = pd.DataFrame(
        {
            "actual_demand_mw": [100.0, 200.0],
            "official_forecast_mw": [90.0, 180.0],
            "corrected_forecast_mw": [95.0, 195.0],
        }
    )

    metrics = forecast_comparison_metrics(df)

    assert metrics["official_mae"] == 15.0
    assert metrics["corrected_mae"] == 5.0
    assert metrics["mae_improvement_pct"] == 66.66666666666666


def test_build_performance_breakdowns_groups_test_rows():
    df = pd.DataFrame(
        {
            "period": pd.date_range("2025-07-01", periods=48, freq="h", tz="UTC"),
            "split": ["test"] * 48,
            "actual_demand_mw": list(range(100, 148)),
            "official_forecast_mw": list(range(90, 138)),
            "corrected_forecast_mw": list(range(98, 146)),
        }
    )

    report = build_performance_breakdowns(df)

    assert report["split"] == "test"
    assert report["overall"]["rows"] == 48
    assert len(report["by_hour"]) == 24
    assert {row["weekday_type"] for row in report["by_weekday_type"]} == {"weekday"}
    assert {row["demand_band"] for row in report["by_demand_band"]} == {
        "normal_demand",
        "top_10_pct_demand",
    }
    assert "operational_risk" in report


def test_max_consecutive_true_counts_runs():
    values = pd.Series([True, True, False, True, True, True, False])

    assert max_consecutive_true(values) == 3


def test_operational_risk_metrics_focuses_on_underprediction():
    df = pd.DataFrame(
        {
            "actual_demand_mw": [100.0, 120.0, 140.0, 160.0],
            "official_forecast_mw": [90.0, 110.0, 170.0, 130.0],
            "corrected_forecast_mw": [95.0, 118.0, 150.0, 155.0],
            "official_residual_mw": [10.0, 10.0, -30.0, 30.0],
            "corrected_residual_mw": [5.0, 2.0, -10.0, 5.0],
        }
    )

    metrics = operational_risk_metrics(df)

    assert metrics["official_underprediction_rate"] == 0.75
    assert metrics["corrected_underprediction_rate"] == 0.75
    assert metrics["official_max_consecutive_underforecast_hours"] == 2
    assert metrics["required_reserve_margin_proxy_mw"] == 30.0
