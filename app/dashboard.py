"""Streamlit dashboard for local GridCast CA exploration."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


st.set_page_config(page_title="GridCast CA", layout="wide")
st.title("GridCast CA")

forecast_path = Path("data/processed/forecast_results.parquet")
if not forecast_path.exists():
    st.info("Run the data and model pipeline to generate forecast_results.parquet.")
    st.stop()

df = pd.read_parquet(forecast_path).sort_values("period")
date_min = df["period"].min().date()
date_max = df["period"].max().date()
selected = st.date_input("Date range", value=(date_min, date_max), min_value=date_min, max_value=date_max)

if isinstance(selected, tuple) and len(selected) == 2:
    start, end = selected
    df = df[(df["period"].dt.date >= start) & (df["period"].dt.date <= end)]

fig = px.line(
    df,
    x="period",
    y=["actual_demand_mw", "official_forecast_mw", "corrected_forecast_mw"],
    labels={"value": "MW", "period": "Hour UTC", "variable": "Series"},
)
st.plotly_chart(fig, use_container_width=True)

if "corrected_residual_mw" in df:
    error_fig = px.line(
        df,
        x="period",
        y="corrected_residual_mw",
        labels={"corrected_residual_mw": "MW"},
    )
    st.plotly_chart(error_fig, use_container_width=True)

anomaly_path = Path("reports/top_anomalies.csv")
if anomaly_path.exists():
    st.header("Anomalies")
    anomalies = pd.read_csv(anomaly_path)
    display_cols = [
        col
        for col in [
            "period",
            "category",
            "corrected_residual_mw",
            "anomaly_score",
            "observed_grid_context",
        ]
        if col in anomalies.columns
    ]
    st.dataframe(anomalies[display_cols].head(20), use_container_width=True, hide_index=True)

    selected_period = st.selectbox("Event", anomalies["period"].head(20))
    event = anomalies[anomalies["period"] == selected_period].head(1)
    st.json(event.to_dict(orient="records")[0])
