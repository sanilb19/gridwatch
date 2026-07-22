"""Build processed hourly model frames from raw EIA parquet extracts."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.data.validate import validate_required_columns


REGION_TYPE_COLUMNS = {
    "D": "actual_demand_mw",
    "DF": "official_forecast_mw",
    "NG": "net_generation_mw",
    "TI": "total_interchange_mw",
}

FUEL_TYPE_COLUMNS = {
    "SUN": "solar_mw",
    "WND": "wind_mw",
    "NG": "natural_gas_mw",
    "WAT": "hydro_mw",
    "HYC": "hydro_mw",
    "NUC": "nuclear_mw",
    "OTH": "other_generation_mw",
}


def _normalized_text(value: object) -> str:
    return str(value).strip().lower().replace("_", " ").replace("-", " ")


def _region_output_column(row: pd.Series) -> str | None:
    type_code = str(row.get("type", "")).strip().upper()
    if type_code in REGION_TYPE_COLUMNS:
        return REGION_TYPE_COLUMNS[type_code]

    label = _normalized_text(row.get("type-name", row.get("type_name", "")))
    if "day ahead" in label and "forecast" in label:
        return "official_forecast_mw"
    if "demand" in label and "forecast" not in label:
        return "actual_demand_mw"
    if "net generation" in label:
        return "net_generation_mw"
    if "interchange" in label:
        return "total_interchange_mw"
    return None


def _fuel_output_column(row: pd.Series) -> str | None:
    for key in ("fueltype", "type"):
        fuel_code = str(row.get(key, "")).strip().upper()
        if fuel_code in FUEL_TYPE_COLUMNS:
            return FUEL_TYPE_COLUMNS[fuel_code]

    label = _normalized_text(row.get("fueltype-name", row.get("type-name", "")))
    if "solar" in label:
        return "solar_mw"
    if "wind" in label:
        return "wind_mw"
    if "natural gas" in label:
        return "natural_gas_mw"
    if "hydro" in label or "water" in label:
        return "hydro_mw"
    if "nuclear" in label:
        return "nuclear_mw"
    if "other" in label:
        return "other_generation_mw"
    return None


def _pivot_hourly_values(df: pd.DataFrame, metric_col: str) -> pd.DataFrame:
    return (
        df.dropna(subset=[metric_col])
        .pivot_table(index="period", columns=metric_col, values="value", aggfunc="mean")
        .reset_index()
        .rename_axis(columns=None)
    )


def process_raw_eia_frames(region: pd.DataFrame, fuel: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return one hourly processed frame with demand, forecast, and observed grid context."""

    validate_required_columns(region, {"period", "value"})
    region_work = region.copy()
    region_work["period"] = pd.to_datetime(region_work["period"], utc=True)
    region_work["value"] = pd.to_numeric(region_work["value"], errors="coerce")
    region_work["metric"] = region_work.apply(_region_output_column, axis=1)
    processed = _pivot_hourly_values(region_work, "metric")

    if fuel is not None and not fuel.empty:
        validate_required_columns(fuel, {"period", "value"})
        fuel_work = fuel.copy()
        fuel_work["period"] = pd.to_datetime(fuel_work["period"], utc=True)
        fuel_work["value"] = pd.to_numeric(fuel_work["value"], errors="coerce")
        fuel_work["metric"] = fuel_work.apply(_fuel_output_column, axis=1)
        fuel_processed = _pivot_hourly_values(fuel_work, "metric")
        processed = processed.merge(fuel_processed, on="period", how="left")

    required = {"period", "actual_demand_mw", "official_forecast_mw"}
    validate_required_columns(processed, required)
    processed = processed.sort_values("period").reset_index(drop=True)

    if {"solar_mw", "wind_mw"}.issubset(processed.columns):
        processed["renewable_share"] = (
            processed[["solar_mw", "wind_mw"]].sum(axis=1) / processed["actual_demand_mw"]
        )
        processed["net_load_proxy_mw"] = (
            processed["actual_demand_mw"] - processed["solar_mw"] - processed["wind_mw"]
        )
    if "solar_mw" in processed:
        processed["solar_ramp_mw"] = processed["solar_mw"].diff()
    if "wind_mw" in processed:
        processed["wind_ramp_mw"] = processed["wind_mw"].diff()

    return processed


def write_processed_model_frame(
    *,
    raw_dir: Path = Path("data/raw"),
    output_path: Path = Path("data/processed/model_frame.parquet"),
) -> Path:
    region_path = raw_dir / "region_data.parquet"
    fuel_path = raw_dir / "fuel_data.parquet"
    if not region_path.exists():
        raise FileNotFoundError(f"Missing {region_path}; run EIA ingestion first.")

    region = pd.read_parquet(region_path)
    fuel = pd.read_parquet(fuel_path) if fuel_path.exists() else None
    processed = process_raw_eia_frames(region, fuel)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    processed.to_parquet(output_path, index=False)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", default=Path("data/raw"), type=Path)
    parser.add_argument(
        "--output-path",
        default=Path("data/processed/model_frame.parquet"),
        type=Path,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = write_processed_model_frame(raw_dir=args.raw_dir, output_path=args.output_path)
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
