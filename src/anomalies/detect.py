"""Residual-based operational anomaly detection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.anomalies.explain import categorize_anomaly, structured_context


def detect_residual_anomalies(
    df: pd.DataFrame,
    *,
    residual_col: str = "corrected_residual_mw",
    window_hours: int = 168,
    z_threshold: float = 3.0,
    min_abs_residual_mw: float = 1_000.0,
    quantile: float = 0.99,
) -> pd.DataFrame:
    """Flag operational anomalies using rolling z-score plus MW threshold."""

    required = {"period", residual_col}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    work = df.sort_values("period").copy()
    shifted = work[residual_col].shift(1)
    rolling_mean = shifted.rolling(window_hours, min_periods=max(24, window_hours // 2)).mean()
    rolling_std = shifted.rolling(window_hours, min_periods=max(24, window_hours // 2)).std()
    work["anomaly_score"] = ((work[residual_col] - rolling_mean).abs() / rolling_std).fillna(0)
    abs_residual = work[residual_col].abs()
    operational_cutoff = max(min_abs_residual_mw, float(abs_residual.quantile(quantile)))
    work["is_anomaly"] = (work["anomaly_score"] >= z_threshold) & (
        abs_residual >= operational_cutoff
    )
    return work


def add_quality_flags(df: pd.DataFrame) -> pd.DataFrame:
    work = df.sort_values("period").copy()
    if "actual_demand_mw" not in work:
        work["quality_flag"] = ""
        return work

    neighbor_median = (
        work["actual_demand_mw"].shift(1).add(work["actual_demand_mw"].shift(-1)) / 2
    )
    demand_gap = (work["actual_demand_mw"] - neighbor_median).abs()
    suspicious_demand = demand_gap >= 8_000

    if "net_generation_mw" in work:
        suspicious_demand &= work["net_generation_mw"] > work["actual_demand_mw"] * 1.5

    work["quality_flag"] = ""
    work.loc[suspicious_demand, "quality_flag"] = "possible_demand_data_discontinuity"
    return work


def build_top_anomalies(df: pd.DataFrame, *, limit: int = 50) -> pd.DataFrame:
    detected = add_quality_flags(detect_residual_anomalies(df))
    anomalies = detected[detected["is_anomaly"]].copy()
    if anomalies.empty:
        return anomalies

    anomalies["category"] = anomalies.apply(categorize_anomaly, axis=1)
    anomalies["observed_grid_context"] = anomalies.apply(
        lambda row: json.dumps(structured_context(row)),
        axis=1,
    )
    return anomalies.sort_values(
        ["anomaly_score", "corrected_residual_mw"],
        ascending=[False, False],
    ).head(limit)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-path",
        default=Path("data/processed/forecast_results.parquet"),
        type=Path,
    )
    parser.add_argument("--output-path", default=Path("reports/top_anomalies.csv"), type=Path)
    parser.add_argument("--limit", default=50, type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input_path.exists():
        raise SystemExit(f"Missing {args.input_path}; run model training first.")

    top_anomalies = build_top_anomalies(pd.read_parquet(args.input_path), limit=args.limit)
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    top_anomalies.to_csv(args.output_path, index=False)
    print(f"Wrote {args.output_path}")


if __name__ == "__main__":
    main()
