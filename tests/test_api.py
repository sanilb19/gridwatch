from __future__ import annotations

import os

import pandas as pd
import pytest
from fastapi import HTTPException

from app.api import anomaly_detail, health


def test_health_returns_ok():
    assert health() == {"status": "ok"}


def test_anomaly_detail_returns_matching_timestamp(tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()
    pd.DataFrame(
        [
            {
                "period": "2025-07-31 21:00:00+00:00",
                "corrected_residual_mw": -17962.5,
                "category": "demand_drop",
            }
        ]
    ).to_csv(reports / "top_anomalies.csv", index=False)

    previous = os.getcwd()
    os.chdir(tmp_path)
    try:
        detail = anomaly_detail("2025-07-31T21:00:00Z")
    finally:
        os.chdir(previous)

    assert detail["category"] == "demand_drop"
    assert detail["period"] == "2025-07-31 21:00:00+00:00"


def test_anomaly_detail_raises_for_missing_event(tmp_path):
    reports = tmp_path / "reports"
    reports.mkdir()
    pd.DataFrame(
        [
            {
                "period": "2025-07-31 21:00:00+00:00",
                "corrected_residual_mw": -17962.5,
                "category": "demand_drop",
            }
        ]
    ).to_csv(reports / "top_anomalies.csv", index=False)

    previous = os.getcwd()
    os.chdir(tmp_path)
    try:
        with pytest.raises(HTTPException) as exc:
            anomaly_detail("2025-08-01T00:00:00Z")
    finally:
        os.chdir(previous)

    assert exc.value.status_code == 404
