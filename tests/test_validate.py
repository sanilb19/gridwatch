from __future__ import annotations

import pandas as pd
import pytest

from src.data.validate import missing_hour_summary, validate_no_duplicate_keys, validate_required_columns


def test_validate_required_columns_reports_missing():
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_required_columns(pd.DataFrame({"period": []}), {"period", "value"})


def test_validate_no_duplicate_keys_raises_with_examples():
    df = pd.DataFrame(
        [
            {"period": "2024-01-01T00", "type": "D", "value": 1},
            {"period": "2024-01-01T00", "type": "D", "value": 2},
        ]
    )

    with pytest.raises(ValueError, match="Duplicate rows"):
        validate_no_duplicate_keys(df, ["period", "type"])


def test_missing_hour_summary_counts_gaps():
    df = pd.DataFrame(
        {
            "period": pd.to_datetime(
                ["2024-01-01T00Z", "2024-01-01T01Z", "2024-01-01T03Z"], utc=True
            ),
            "route": ["region", "region", "region"],
            "type": ["D", "D", "D"],
        }
    )

    summary = missing_hour_summary(df)

    assert summary["missing_hours"].iloc[0] == 1

