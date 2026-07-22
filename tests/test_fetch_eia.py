from __future__ import annotations

import pandas as pd
import pytest

from src.data.fetch_eia import EiaRoute, fetch_route, normalize_eia_frame


class FakeResponse:
    def __init__(self, payload: dict):
        self.payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return self.payload


class FakeSession:
    def __init__(self):
        self.calls = []

    def get(self, url, params, timeout):
        self.calls.append((url, params, timeout))
        offset = params["offset"]
        data = [
            {"period": "2024-07-01T00", "value": "100", "type": "D", "value-units": "megawatthours"},
            {"period": "2024-07-01T01", "value": "101", "type": "D", "value-units": "megawatthours"},
            {"period": "2024-07-01T02", "value": "102", "type": "D", "value-units": "megawatthours"},
        ]
        page = data[offset : offset + params["length"]]
        return FakeResponse({"response": {"total": "3", "data": page}})


def test_fetch_route_paginates(monkeypatch):
    fake_session = FakeSession()
    monkeypatch.setattr("src.data.fetch_eia.requests.Session", lambda: fake_session)

    df = fetch_route(
        EiaRoute("region", "electricity/rto/region-data"),
        api_key="key",
        start="2024-07-01T00",
        end="2024-07-01T03",
        page_length=2,
    )

    assert len(df) == 3
    assert len(fake_session.calls) == 2
    assert fake_session.calls[0][1]["offset"] == 0
    assert fake_session.calls[1][1]["offset"] == 2


def test_normalize_eia_frame_converts_types():
    df = pd.DataFrame(
        [
            {"period": "2024-07-01T00", "value": "123.4", "value-units": "megawatthours"},
        ]
    )

    normalized = normalize_eia_frame(df, route_name="region")

    assert str(normalized["period"].dtype) == "datetime64[ns, UTC]"
    assert normalized["value"].iloc[0] == pytest.approx(123.4)
    assert normalized["route"].iloc[0] == "region"

