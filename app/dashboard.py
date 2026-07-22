"""Streamlit dashboard for local GridWatch CA exploration."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


FORECAST_PATH = Path("data/processed/forecast_results.parquet")
ANOMALY_PATH = Path("reports/top_anomalies.csv")
MODEL_METRICS_PATH = Path("reports/model_metrics.json")
BASELINE_METRICS_PATH = Path("reports/baseline_metrics.json")
PERFORMANCE_BREAKDOWNS_PATH = Path("reports/performance_breakdowns.json")

SERIES_LABELS = {
    "actual_demand_mw": "Actual demand",
    "official_forecast_mw": "Official day-ahead forecast",
    "corrected_forecast_mw": "AI-corrected forecast",
    "official_residual_mw": "Official forecast error",
    "corrected_residual_mw": "Corrected forecast error",
}


def load_json(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def format_mw(value: float | int | None) -> str:
    if value is None:
        return "-"
    return f"{value:,.0f} MW"


def format_pct(value: float | int | None) -> str:
    if value is None:
        return "-"
    return f"{value:.1f}%"


def metric_value(metrics: dict, path: list[str]) -> float | None:
    current: object = metrics
    for key in path:
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    return float(current) if current is not None else None


def breakdown_table(
    rows: list[dict],
    label_col: str,
    display_label: str = "Segment",
) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    table = pd.DataFrame(rows)
    return table.rename(
        columns={
            label_col: display_label,
            "rows": "Rows",
            "official_mae": "Official MAE",
            "corrected_mae": "Corrected MAE",
            "mae_improvement_pct": "MAE Improvement %",
            "official_bias": "Official Bias",
            "corrected_bias": "Corrected Bias",
        }
    )


st.set_page_config(page_title="GridWatch CA", layout="wide")
st.title("GridWatch CA")
st.caption(
    "An AI audit of CAISO's publicly submitted day-ahead demand forecasts using "
    "DOE/EIA hourly grid data. Residuals are actual demand minus forecast, measured in MW."
)

if not FORECAST_PATH.exists():
    st.info("Run `make data`, `make process`, `make train`, and `make anomalies` first.")
    st.stop()

all_forecasts = pd.read_parquet(FORECAST_PATH).sort_values("period")
metrics = load_json(MODEL_METRICS_PATH)
baseline_metrics = load_json(BASELINE_METRICS_PATH)
breakdowns = load_json(PERFORMANCE_BREAKDOWNS_PATH)
test_forecasts = all_forecasts[all_forecasts["split"] == "test"]

st.subheader("Forecast Reliability Summary")
metric_cols = st.columns(4)
official_mae = metric_value(metrics, ["test", "official", "mae"])
corrected_mae = metric_value(metrics, ["test", "corrected", "mae"])
improvement = metric_value(metrics, ["test", "mae_improvement_pct"])
model_type = metrics.get("model_type", "unknown")
metric_cols[0].metric("Official forecast MAE", format_mw(official_mae))
metric_cols[1].metric("Corrected forecast MAE", format_mw(corrected_mae))
metric_cols[2].metric("MAE improvement", format_pct(improvement))
metric_cols[3].metric("Audit model", str(model_type).replace("_", " ").title())

split_options = ["test", "validation", "train", "all"]
split_label = st.selectbox(
    "Evaluation window",
    split_options,
    index=0 if not test_forecasts.empty else 3,
    format_func=lambda value: {
        "test": "Test period",
        "validation": "Validation period",
        "train": "Training period",
        "all": "All available rows",
    }[value],
)
window = (
    all_forecasts
    if split_label == "all"
    else all_forecasts[all_forecasts["split"] == split_label]
)
date_min = window["period"].min().date()
date_max = window["period"].max().date()
selected = st.date_input(
    "Date range",
    value=(date_min, date_max),
    min_value=all_forecasts["period"].min().date(),
    max_value=all_forecasts["period"].max().date(),
)

filtered = window.copy()
if isinstance(selected, tuple) and len(selected) == 2:
    start, end = selected
    filtered = filtered[
        (filtered["period"].dt.date >= start) & (filtered["period"].dt.date <= end)
    ]

if filtered.empty:
    st.warning("No rows match the selected filters.")
    st.stop()

st.subheader("Official Forecast Audit")
st.caption(
    "This chart compares actual CAISO demand with the official EIA/CAISO day-ahead "
    "forecast and an audit model's corrected forecast."
)
forecast_fig = px.line(
    filtered,
    x="period",
    y=["actual_demand_mw", "official_forecast_mw", "corrected_forecast_mw"],
    labels={
        "period": "Hour (UTC)",
        "value": "Demand (MW)",
        "variable": "Series",
    },
)
forecast_fig.for_each_trace(
    lambda trace: trace.update(name=SERIES_LABELS.get(trace.name, trace.name))
)
forecast_fig.update_layout(legend_title_text="", hovermode="x unified")
st.plotly_chart(forecast_fig, width="stretch")

st.subheader("Forecast Error Before And After Correction")
st.caption(
    "Forecast error is actual demand minus forecast. Positive values mean demand was "
    "higher than forecast; negative values mean demand was lower than forecast. "
    "The zero line is a perfect forecast."
)
error_fig = px.line(
    filtered,
    x="period",
    y=["official_residual_mw", "corrected_residual_mw"],
    labels={
        "period": "Hour (UTC)",
        "value": "Forecast error: actual - forecast (MW)",
        "variable": "Error series",
    },
)
error_fig.for_each_trace(
    lambda trace: trace.update(name=SERIES_LABELS.get(trace.name, trace.name))
)
error_fig.add_hline(y=0, line_color="#666", line_dash="dash", annotation_text="Perfect forecast")
error_fig.update_layout(legend_title_text="", hovermode="x unified")
st.plotly_chart(error_fig, width="stretch")

st.subheader("Error Pattern By Hour Of Day")
st.caption("Average absolute forecast error in the selected window, grouped by UTC hour.")
hourly = (
    filtered.assign(
        official_abs_error_mw=filtered["official_residual_mw"].abs(),
        corrected_abs_error_mw=filtered["corrected_residual_mw"].abs(),
    )
    .groupby("hour", as_index=False)[["official_abs_error_mw", "corrected_abs_error_mw"]]
    .mean()
)
hour_fig = px.bar(
    hourly,
    x="hour",
    y=["official_abs_error_mw", "corrected_abs_error_mw"],
    barmode="group",
    labels={
        "hour": "UTC hour of day",
        "value": "Mean absolute error (MW)",
        "variable": "Forecast",
    },
)
hour_fig.for_each_trace(
    lambda trace: trace.update(
        name={
            "official_abs_error_mw": "Official forecast",
            "corrected_abs_error_mw": "AI-corrected forecast",
        }.get(trace.name, trace.name)
    )
)
hour_fig.update_layout(legend_title_text="")
st.plotly_chart(hour_fig, width="stretch")

st.subheader("Operational Risk Metrics")
if breakdowns.get("operational_risk"):
    risk = breakdowns["operational_risk"]
    risk_cols = st.columns(4)
    risk_cols[0].metric(
        "Official underprediction rate",
        format_pct(risk["official_underprediction_rate"] * 100),
    )
    risk_cols[1].metric(
        "Corrected underprediction rate",
        format_pct(risk["corrected_underprediction_rate"] * 100),
    )
    risk_cols[2].metric(
        "Worst 1% official underprediction",
        format_mw(risk["official_worst_1pct_underprediction_mw"]),
    )
    risk_cols[3].metric(
        "Max underforecast run",
        f"{risk['official_max_consecutive_underforecast_hours']} hours",
    )
    st.caption(
        "Underprediction means actual demand exceeded the forecast. The reserve-margin "
        "proxy is the largest official underforecast in the test period."
    )
else:
    st.info("Run `make report` to generate operational risk metrics.")

st.subheader("Model Report")
if breakdowns:
    st.caption(
        "These tables show whether the correction helps consistently across the "
        "chronological test period."
    )
    report_cols = st.columns(2)
    month_table = breakdown_table(breakdowns.get("by_month", []), "month", "Month")
    demand_table = breakdown_table(breakdowns.get("by_demand_band", []), "demand_band")
    weekday_table = breakdown_table(breakdowns.get("by_weekday_type", []), "weekday_type")

    with report_cols[0]:
        st.markdown("**Monthly Test Performance**")
        st.dataframe(
            month_table,
            width="stretch",
            hide_index=True,
            column_config={
                "Official MAE": st.column_config.NumberColumn(format="%.0f MW"),
                "Corrected MAE": st.column_config.NumberColumn(format="%.0f MW"),
                "MAE Improvement %": st.column_config.NumberColumn(format="%.1f%%"),
                "Official Bias": st.column_config.NumberColumn(format="%.0f MW"),
                "Corrected Bias": st.column_config.NumberColumn(format="%.0f MW"),
            },
        )

    with report_cols[1]:
        st.markdown("**Peak And Calendar Slices**")
        st.dataframe(
            pd.concat([demand_table, weekday_table], ignore_index=True),
            width="stretch",
            hide_index=True,
            column_config={
                "Official MAE": st.column_config.NumberColumn(format="%.0f MW"),
                "Corrected MAE": st.column_config.NumberColumn(format="%.0f MW"),
                "MAE Improvement %": st.column_config.NumberColumn(format="%.1f%%"),
                "Official Bias": st.column_config.NumberColumn(format="%.0f MW"),
                "Corrected Bias": st.column_config.NumberColumn(format="%.0f MW"),
            },
        )
else:
    st.info("Run `make report` to generate grouped performance breakdowns.")

st.subheader("Anomaly Review")
if ANOMALY_PATH.exists():
    anomalies = pd.read_csv(ANOMALY_PATH)
    if "quality_flag" in anomalies:
        anomalies["quality_flag"] = anomalies["quality_flag"].fillna("")
    anomaly_display = anomalies.rename(
        columns={
            "period": "Hour (UTC)",
            "category": "Category",
            "corrected_residual_mw": "Corrected forecast error (MW)",
            "anomaly_score": "Residual anomaly score",
            "quality_flag": "Quality flag",
            "observed_grid_context": "Observed grid context",
        }
    )
    display_cols = [
        col
        for col in [
            "Hour (UTC)",
            "Category",
            "Corrected forecast error (MW)",
            "Residual anomaly score",
            "Quality flag",
            "Observed grid context",
        ]
        if col in anomaly_display.columns
    ]
    st.caption(
        "Rows are unusual corrected-forecast residuals. These are operational anomalies, "
        "not outage claims."
    )
    st.dataframe(
        anomaly_display[display_cols].head(20),
        width="stretch",
        hide_index=True,
    )

    selected_period = st.selectbox("Inspect anomaly hour", anomalies["period"].head(20))
    event = anomalies[anomalies["period"] == selected_period].head(1).iloc[0]
    detail_cols = st.columns(4)
    detail_cols[0].metric("Actual demand", format_mw(event.get("actual_demand_mw")))
    detail_cols[1].metric("Official forecast", format_mw(event.get("official_forecast_mw")))
    detail_cols[2].metric("Corrected forecast", format_mw(event.get("corrected_forecast_mw")))
    detail_cols[3].metric("Corrected error", format_mw(event.get("corrected_residual_mw")))

    surrounding = all_forecasts[
        (
            all_forecasts["period"]
            >= pd.Timestamp(selected_period) - pd.Timedelta(hours=48)
        )
        & (
            all_forecasts["period"]
            <= pd.Timestamp(selected_period) + pd.Timedelta(hours=24)
        )
    ]
    context_fig = go.Figure()
    for col in ["actual_demand_mw", "official_forecast_mw", "corrected_forecast_mw"]:
        context_fig.add_trace(
            go.Scatter(
                x=surrounding["period"],
                y=surrounding[col],
                mode="lines",
                name=SERIES_LABELS[col],
            )
        )
    context_fig.add_vline(
        x=pd.Timestamp(selected_period),
        line_dash="dot",
        line_color="#c0392b",
        annotation_text="Selected anomaly",
    )
    context_fig.update_layout(
        xaxis_title="Hour (UTC)",
        yaxis_title="Demand (MW)",
        legend_title_text="",
        hovermode="x unified",
    )
    st.plotly_chart(context_fig, width="stretch")
else:
    st.info("Run `make anomalies` to generate anomaly results.")

with st.expander("Baseline Metrics"):
    st.json(baseline_metrics)
