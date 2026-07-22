from __future__ import annotations

import pandas as pd

from src.models.evaluate import build_performance_breakdowns, forecast_comparison_metrics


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
