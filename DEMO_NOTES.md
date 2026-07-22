# Demo Notes

## Current Result

The full run uses CAISO hourly EIA data from `2023-01-01T00` through `2026-06-30T00`.
Training uses data before `2025-01-01`, validation uses January through June 2025, and the test period starts on `2025-07-01`.

On the chronological test period:

- Official day-ahead forecast MAE: `2,337 MW`
- AI-corrected forecast MAE: `853 MW`
- MAE improvement: `63.5%`
- Official forecast bias: `2,094 MW`
- Corrected forecast bias: `525 MW`
- Official underprediction rate: `81.5%`
- Corrected underprediction rate: `65.7%`
- Worst 1% official underprediction: `9,277 MW`
- Worst 1% corrected underprediction: `3,717 MW`
- Top anomaly candidates generated: `50`

The correction improves every monthly test slice in the generated performance report. The weakest month is March 2026, still improving MAE by about `52.3%`. Peak-demand hours improve by about `55.4%`, which is lower than the overall result but still strong.

The dashboard should be framed as **GridWatch CA**, a forecast-reliability audit. The central question is not whether this is a new generic load forecaster; it is when CAISO's submitted forecast misses, how risky underprediction is, and what evidence appears around large misses.

The largest anomaly currently looks more like a possible demand data discontinuity than a grid event: demand drops from roughly `30 GW` to `11.8 GW` for one hour while net generation remains around `27.7 GW`, then demand returns near `30 GW`. The anomaly report includes a `quality_flag` column so these cases are visible instead of over-interpreted.

## Demo Flow

1. Open the dashboard with `make run-dashboard`.
2. Start with **Forecast Reliability Summary** and explain MAE as average absolute forecast error.
3. Show **Official Forecast Audit** to compare actual demand, official forecast, and corrected forecast.
4. Show **Forecast Error Before And After Correction**. Positive error means demand came in above forecast; negative error means demand came in below forecast.
5. Use **Error Pattern By Hour Of Day** to show whether the correction helps across daily operating patterns.
6. Use **Model Report** to show monthly and peak-demand breakdowns.
7. Use **Anomaly Review** to select a high-residual event and inspect the surrounding 72-hour window.

## Caveats

- The current local run uses XGBoost. On macOS, `make fix-libomp` repairs local OpenMP linkage by reusing the `libomp` bundled with scikit-learn in the virtualenv.
- The anomaly detector flags operational anomaly candidates, not outages or equipment failures.
- The model uses forecast-safe lag and calendar features. Same-hour observed generation is only used for post-hour anomaly context.
- Before making broad claims, manually inspect the largest anomalies and validate behavior around daylight saving transitions, holidays, and extreme heat days.
