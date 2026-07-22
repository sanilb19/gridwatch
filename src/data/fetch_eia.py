"""Fetch CAISO hourly grid data from the EIA API v2."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from src.data.validate import validate_no_duplicate_keys, validate_required_columns


BASE_URL = "https://api.eia.gov/v2"
DEFAULT_RESPONDENT = "CISO"
DEFAULT_PAGE_LENGTH = 5_000


@dataclass(frozen=True)
class EiaRoute:
    """EIA API route plus the facet used for CAISO filtering."""

    name: str
    path: str
    respondent_facet: str = "respondent"

    @property
    def url(self) -> str:
        return f"{BASE_URL}/{self.path.strip('/')}/data/"


REGION_ROUTE = EiaRoute("region", "electricity/rto/region-data")
FUEL_ROUTE = EiaRoute("fuel", "electricity/rto/fuel-type-data")


def _params(
    *,
    api_key: str,
    route: EiaRoute,
    start: str,
    end: str,
    respondent: str,
    offset: int,
    length: int,
) -> dict[str, Any]:
    return {
        "api_key": api_key,
        "frequency": "hourly",
        "data[]": "value",
        f"facets[{route.respondent_facet}][]": respondent,
        "start": start,
        "end": end,
        "sort[0][column]": "period",
        "sort[0][direction]": "asc",
        "offset": offset,
        "length": length,
    }


def fetch_route(
    route: EiaRoute,
    *,
    api_key: str,
    start: str,
    end: str,
    respondent: str = DEFAULT_RESPONDENT,
    page_length: int = DEFAULT_PAGE_LENGTH,
    timeout: int = 60,
) -> pd.DataFrame:
    """Fetch all rows for an EIA route using offset pagination."""

    rows: list[dict[str, Any]] = []
    total: int | None = None
    offset = 0
    session = requests.Session()

    while total is None or offset < total:
        response = session.get(
            route.url,
            params=_params(
                api_key=api_key,
                route=route,
                start=start,
                end=end,
                respondent=respondent,
                offset=offset,
                length=page_length,
            ),
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()

        if "error" in payload:
            message = payload["error"].get("message", payload["error"])
            raise RuntimeError(f"EIA API error for {route.name}: {message}")

        response_body = payload.get("response", {})
        page = response_body.get("data", [])
        if total is None:
            total = int(response_body.get("total", len(page)))

        rows.extend(page)
        if not page:
            break
        offset += page_length

    return normalize_eia_frame(pd.DataFrame(rows), route_name=route.name)


def normalize_eia_frame(df: pd.DataFrame, *, route_name: str) -> pd.DataFrame:
    """Normalize EIA rows while preserving route-specific metadata columns."""

    if df.empty:
        return df

    normalized = df.copy()
    normalized["period"] = pd.to_datetime(
        normalized["period"], errors="raise", utc=True
    ).astype("datetime64[ns, UTC]")
    normalized["value"] = pd.to_numeric(normalized["value"], errors="coerce")
    normalized["route"] = route_name

    unit_columns = [col for col in normalized.columns if col.endswith("-units")]
    for col in unit_columns:
        normalized[col] = normalized[col].astype("string")

    ordered = ["period", "route", "value"]
    ordered += [col for col in normalized.columns if col not in ordered]
    return normalized[ordered].sort_values(ordered[:2]).reset_index(drop=True)


def write_raw_datasets(
    *,
    start: str,
    end: str,
    output_dir: Path = Path("data/raw"),
    api_key: str | None = None,
) -> tuple[Path, Path]:
    """Fetch and write raw region and fuel datasets."""

    resolved_key = api_key or os.environ.get("EIA_API_KEY")
    if not resolved_key:
        raise RuntimeError("Set EIA_API_KEY or pass api_key before fetching EIA data.")

    output_dir.mkdir(parents=True, exist_ok=True)
    region = fetch_route(REGION_ROUTE, api_key=resolved_key, start=start, end=end)
    fuel = fetch_route(FUEL_ROUTE, api_key=resolved_key, start=start, end=end)

    validate_required_columns(region, {"period", "value", "route"})
    validate_required_columns(fuel, {"period", "value", "route"})
    validate_no_duplicate_keys(region, ["period", "route", "type"] if "type" in region else ["period", "route"])
    fuel_keys = ["period", "route"]
    if "fueltype" in fuel.columns:
        fuel_keys.append("fueltype")
    elif "type" in fuel.columns:
        fuel_keys.append("type")
    validate_no_duplicate_keys(fuel, fuel_keys)

    region_path = output_dir / "region_data.parquet"
    fuel_path = output_dir / "fuel_data.parquet"
    region.to_parquet(region_path, index=False)
    fuel.to_parquet(fuel_path, index=False)
    return region_path, fuel_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, help="Inclusive EIA start period, e.g. 2024-07-01T00")
    parser.add_argument("--end", required=True, help="Inclusive EIA end period, e.g. 2024-08-01T00")
    parser.add_argument("--output-dir", default="data/raw", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    region_path, fuel_path = write_raw_datasets(
        start=args.start,
        end=args.end,
        output_dir=args.output_dir,
    )
    print(f"Wrote {region_path}")
    print(f"Wrote {fuel_path}")


if __name__ == "__main__":
    main()
