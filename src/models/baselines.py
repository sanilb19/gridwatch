"""Naive and official forecast baselines."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.features.build_features import build_model_frame
from src.models.evaluate import regression_metrics


def add_baseline_predictions(df: pd.DataFrame) -> pd.DataFrame:
    work = build_model_frame(df)
    work["pred_official_mw"] = work["official_forecast_mw"]
    work["pred_yesterday_mw"] = work["demand_lag_24h"]
    work["pred_last_week_mw"] = work["demand_lag_168h"]
    return work


def evaluate_baselines(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    work = add_baseline_predictions(df).dropna(
        subset=["actual_demand_mw", "pred_official_mw", "pred_yesterday_mw", "pred_last_week_mw"]
    )
    return {
        "official": regression_metrics(work["actual_demand_mw"], work["pred_official_mw"]),
        "yesterday": regression_metrics(work["actual_demand_mw"], work["pred_yesterday_mw"]),
        "last_week": regression_metrics(work["actual_demand_mw"], work["pred_last_week_mw"]),
    }


def main() -> None:
    input_path = Path("data/processed/model_frame.parquet")
    if not input_path.exists():
        raise SystemExit(f"Missing {input_path}; build processed model frame first.")

    metrics = evaluate_baselines(pd.read_parquet(input_path))
    output_path = Path("reports/baseline_metrics.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

