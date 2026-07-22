"""Validation checks for raw and processed grid data."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd


def validate_required_columns(df: pd.DataFrame, required: Iterable[str]) -> None:
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def validate_no_duplicate_keys(df: pd.DataFrame, keys: list[str]) -> None:
    validate_required_columns(df, keys)
    duplicated = df.duplicated(keys, keep=False)
    if duplicated.any():
        examples = df.loc[duplicated, keys].head(5).to_dict(orient="records")
        raise ValueError(f"Duplicate rows for keys {keys}: {examples}")


def missing_hour_summary(df: pd.DataFrame, timestamp_col: str = "period") -> pd.DataFrame:
    """Return missing UTC hours between each series' min and max timestamp."""

    validate_required_columns(df, {timestamp_col})
    grouping_cols = [col for col in ("route", "type", "fueltype", "respondent") if col in df.columns]
    if not grouping_cols:
        grouping_cols = ["__all__"]
        work = df.assign(__all__="all")
    else:
        work = df

    summaries = []
    for key, group in work.groupby(grouping_cols, dropna=False):
        observed = pd.DatetimeIndex(pd.to_datetime(group[timestamp_col], utc=True).dropna().unique())
        if observed.empty:
            continue
        expected = pd.date_range(observed.min(), observed.max(), freq="h", tz="UTC")
        missing = expected.difference(observed)
        key_values = key if isinstance(key, tuple) else (key,)
        row = dict(zip(grouping_cols, key_values, strict=True))
        row["start"] = observed.min()
        row["end"] = observed.max()
        row["observed_hours"] = len(observed)
        row["missing_hours"] = len(missing)
        summaries.append(row)

    return pd.DataFrame(summaries)

