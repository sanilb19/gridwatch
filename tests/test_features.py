from __future__ import annotations

import pandas as pd
import pytest

from src.features.build_features import (
    assert_no_observed_after_hour_features,
    build_model_frame,
    forecast_feature_columns,
)


def test_build_model_frame_uses_shifted_rolls():
    df = pd.DataFrame(
        {
            "period": pd.date_range("2024-01-01", periods=200, freq="h", tz="UTC"),
            "actual_demand_mw": range(200),
            "official_forecast_mw": range(10, 210),
        }
    )

    features = build_model_frame(df)

    assert features.loc[24, "demand_lag_24h"] == 0
    assert features.loc[24, "forecast_error_mw"] == -10
    assert "actual_demand_mw" not in forecast_feature_columns(features)


def test_future_observed_feature_guard():
    with pytest.raises(ValueError, match="future-observed"):
        assert_no_observed_after_hour_features(["official_forecast_mw", "solar_mw"])

