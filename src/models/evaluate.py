"""Forecast evaluation metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def regression_metrics(actual: pd.Series, predicted: pd.Series) -> dict[str, float]:
    errors = actual - predicted
    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(np.square(errors)))),
        "bias": float(np.mean(errors)),
    }


def improvement_pct(baseline_mae: float, candidate_mae: float) -> float:
    if baseline_mae == 0:
        return 0.0
    return float((baseline_mae - candidate_mae) / baseline_mae * 100)


def forecast_comparison_metrics(df: pd.DataFrame) -> dict[str, float]:
    official = regression_metrics(df["actual_demand_mw"], df["official_forecast_mw"])
    corrected = regression_metrics(df["actual_demand_mw"], df["corrected_forecast_mw"])
    return {
        "rows": int(len(df)),
        "official_mae": official["mae"],
        "corrected_mae": corrected["mae"],
        "mae_improvement_pct": improvement_pct(official["mae"], corrected["mae"]),
        "official_bias": official["bias"],
        "corrected_bias": corrected["bias"],
    }


def max_consecutive_true(values: pd.Series) -> int:
    longest = 0
    current = 0
    for value in values.fillna(False):
        if bool(value):
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def operational_risk_metrics(df: pd.DataFrame) -> dict[str, float | int]:
    work = df.copy()
    if "official_residual_mw" not in work:
        work["official_residual_mw"] = work["actual_demand_mw"] - work["official_forecast_mw"]
    if "corrected_residual_mw" not in work:
        work["corrected_residual_mw"] = work["actual_demand_mw"] - work["corrected_forecast_mw"]

    official_under = work["official_residual_mw"] > 0
    corrected_under = work["corrected_residual_mw"] > 0
    peak_cutoff = df["actual_demand_mw"].quantile(0.9)
    peak_hours = work[work["actual_demand_mw"] >= peak_cutoff]
    official_under_mw = work["official_residual_mw"].clip(lower=0)
    corrected_under_mw = work["corrected_residual_mw"].clip(lower=0)

    return {
        "rows": int(len(df)),
        "official_underprediction_rate": float(official_under.mean()),
        "corrected_underprediction_rate": float(corrected_under.mean()),
        "official_worst_1pct_underprediction_mw": float(official_under_mw.quantile(0.99)),
        "corrected_worst_1pct_underprediction_mw": float(corrected_under_mw.quantile(0.99)),
        "official_peak_hour_mae": regression_metrics(
            peak_hours["actual_demand_mw"], peak_hours["official_forecast_mw"]
        )["mae"],
        "corrected_peak_hour_mae": regression_metrics(
            peak_hours["actual_demand_mw"], peak_hours["corrected_forecast_mw"]
        )["mae"],
        "official_max_consecutive_underforecast_hours": max_consecutive_true(official_under),
        "corrected_max_consecutive_underforecast_hours": max_consecutive_true(corrected_under),
        "required_reserve_margin_proxy_mw": float(official_under_mw.max()),
    }


def grouped_forecast_breakdown(
    df: pd.DataFrame,
    group_col: str,
) -> list[dict[str, float | int | str]]:
    rows = []
    for group_value, group in df.groupby(group_col, dropna=False):
        metrics = forecast_comparison_metrics(group)
        metrics[group_col] = group_value
        rows.append(metrics)
    return rows


def build_performance_breakdowns(df: pd.DataFrame, *, split: str = "test") -> dict[str, object]:
    required = {
        "period",
        "actual_demand_mw",
        "official_forecast_mw",
        "corrected_forecast_mw",
        "split",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    work = df[df["split"] == split].copy()
    if work.empty:
        raise ValueError(f"No rows found for split={split!r}.")

    period = pd.to_datetime(work["period"], utc=True)
    work["month"] = period.dt.strftime("%Y-%m")
    work["hour"] = period.dt.hour
    work["weekday_type"] = np.where(period.dt.dayofweek >= 5, "weekend", "weekday")
    peak_cutoff = work["actual_demand_mw"].quantile(0.9)
    work["demand_band"] = np.where(
        work["actual_demand_mw"] >= peak_cutoff,
        "top_10_pct_demand",
        "normal_demand",
    )

    return {
        "split": split,
        "overall": forecast_comparison_metrics(work),
        "operational_risk": operational_risk_metrics(work),
        "by_month": grouped_forecast_breakdown(work, "month"),
        "by_hour": grouped_forecast_breakdown(work, "hour"),
        "by_weekday_type": grouped_forecast_breakdown(work, "weekday_type"),
        "by_demand_band": grouped_forecast_breakdown(work, "demand_band"),
    }


def write_performance_breakdowns(
    *,
    input_path: Path = Path("data/processed/forecast_results.parquet"),
    output_path: Path = Path("reports/performance_breakdowns.json"),
    split: str = "test",
) -> Path:
    if not input_path.exists():
        raise FileNotFoundError(f"Missing {input_path}; run model training first.")

    report = build_performance_breakdowns(pd.read_parquet(input_path), split=split)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n")
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-path",
        default=Path("data/processed/forecast_results.parquet"),
        type=Path,
    )
    parser.add_argument(
        "--output-path",
        default=Path("reports/performance_breakdowns.json"),
        type=Path,
    )
    parser.add_argument("--split", default="test")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = write_performance_breakdowns(
        input_path=args.input_path,
        output_path=args.output_path,
        split=args.split,
    )
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
