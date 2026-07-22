from __future__ import annotations

import pandas as pd

from src.data.process import process_raw_eia_frames


def test_process_raw_eia_frames_pivots_region_and_fuel_data():
    periods = pd.date_range("2024-07-01", periods=2, freq="h", tz="UTC")
    region = pd.DataFrame(
        [
            {"period": periods[0], "type": "D", "value": "40000"},
            {"period": periods[0], "type": "DF", "value": "39500"},
            {"period": periods[0], "type": "NG", "value": "31000"},
            {"period": periods[0], "type": "TI", "value": "-2000"},
            {"period": periods[1], "type": "D", "value": "41000"},
            {"period": periods[1], "type": "DF", "value": "40500"},
            {"period": periods[1], "type": "NG", "value": "32000"},
            {"period": periods[1], "type": "TI", "value": "-1500"},
        ]
    )
    fuel = pd.DataFrame(
        [
            {"period": periods[0], "fueltype": "SUN", "value": "8000"},
            {"period": periods[0], "fueltype": "WND", "value": "2000"},
            {"period": periods[0], "fueltype": "NG", "value": "15000"},
            {"period": periods[1], "fueltype": "SUN", "value": "7000"},
            {"period": periods[1], "fueltype": "WND", "value": "2500"},
            {"period": periods[1], "fueltype": "NG", "value": "16000"},
        ]
    )

    processed = process_raw_eia_frames(region, fuel)

    assert list(processed["actual_demand_mw"]) == [40_000, 41_000]
    assert list(processed["official_forecast_mw"]) == [39_500, 40_500]
    assert list(processed["solar_mw"]) == [8_000, 7_000]
    assert processed.loc[1, "solar_ramp_mw"] == -1_000
    assert processed.loc[0, "net_load_proxy_mw"] == 30_000


def test_process_raw_eia_frames_uses_readable_labels():
    region = pd.DataFrame(
        [
            {"period": "2024-07-01T00Z", "type-name": "Demand", "value": "100"},
            {"period": "2024-07-01T00Z", "type-name": "Day-ahead demand forecast", "value": "95"},
        ]
    )

    processed = process_raw_eia_frames(region)

    assert processed.loc[0, "actual_demand_mw"] == 100
    assert processed.loc[0, "official_forecast_mw"] == 95
