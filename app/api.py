"""FastAPI service for GridWatch CA artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query


app = FastAPI(title="GridWatch CA", version="0.1.0")


def _read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def _utc_timestamp(value: str) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        return timestamp.tz_localize("UTC")
    return timestamp.tz_convert("UTC")


def _records(df: pd.DataFrame) -> list[dict]:
    work = df.copy()
    for col in work.select_dtypes(include=["datetimetz", "datetime64[ns]"]).columns:
        work[col] = work[col].astype(str)
    return work.to_dict(orient="records")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/metrics")
def metrics() -> dict:
    model_metrics = Path("reports/model_metrics.json")
    baseline_metrics = Path("reports/baseline_metrics.json")
    return {
        "model": _read_json(model_metrics),
        "baselines": _read_json(baseline_metrics),
    }


@app.get("/forecast")
def forecast(start: str | None = None, end: str | None = None, limit: int = Query(1000, le=10_000)):
    path = Path("data/processed/forecast_results.parquet")
    if not path.exists():
        raise HTTPException(status_code=404, detail="Forecast results have not been generated yet.")

    df = pd.read_parquet(path)
    if start:
        df = df[df["period"] >= _utc_timestamp(start)]
    if end:
        df = df[df["period"] <= _utc_timestamp(end)]
    return _records(df.sort_values("period").head(limit))


@app.get("/anomalies")
def anomalies(limit: int = Query(20, le=500)):
    path = Path("reports/top_anomalies.csv")
    if not path.exists():
        raise HTTPException(status_code=404, detail="Anomalies have not been generated yet.")

    df = pd.read_csv(path)
    return _records(df.head(limit))


@app.get("/anomalies/{timestamp}")
def anomaly_detail(timestamp: str) -> dict:
    path = Path("reports/top_anomalies.csv")
    if not path.exists():
        raise HTTPException(status_code=404, detail="Anomalies have not been generated yet.")

    target = _utc_timestamp(timestamp)
    df = pd.read_csv(path)
    if "period" not in df:
        raise HTTPException(status_code=500, detail="Anomaly report is missing period column.")

    periods = pd.to_datetime(df["period"], utc=True)
    matches = df[periods == target]
    if matches.empty:
        raise HTTPException(status_code=404, detail="Anomaly not found.")
    return _records(matches.head(1))[0]
