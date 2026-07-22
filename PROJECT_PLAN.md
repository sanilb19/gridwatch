# GridWatch CA Project Plan

## Goal

Build a one-week MVP that uses DOE/EIA hourly grid data for the California Independent System Operator (CAISO) to audit the reliability of the official day-ahead demand forecast:

- Compare actual demand against the EIA/CAISO day-ahead demand forecast.
- Measure underprediction risk, peak-hour misses, and repeated underforecast runs.
- Train a residual correction model for forecast error:
  `forecast_error_mw = actual_demand_mw - official_forecast_mw`.
- Produce a corrected forecast:
  `corrected_forecast_mw = official_forecast_mw + predicted_forecast_error_mw`.
- Separate likely source-data anomalies from credible forecast misses.
- Connect large misses to observed generation, interchange, and ramp context.
- Serve metrics, forecasts, and anomalies through a FastAPI API and Streamlit dashboard.

The project should investigate when the official forecast fails and when learned correction helps. Do not claim that this system operationally outperforms CAISO.

## Current Repository Status

The repository already includes a functional scaffold:

- `src/data/fetch_eia.py`: EIA API v2 ingestion with offset pagination and numeric/timestamp normalization.
- `src/data/process.py`: raw regional/fuel parquet processing into `data/processed/model_frame.parquet`.
- `src/data/validate.py`: raw-data validation helpers.
- `src/features/build_features.py`: calendar and lag features with a guard against future-observed forecast inputs.
- `src/models/baselines.py`: official forecast, yesterday, and last-week baselines.
- `src/models/train.py`: residual model training with chronological splits and saved forecast results.
- `src/models/evaluate.py`: MAE, RMSE, bias, improvement metrics, and grouped test reports.
- `src/anomalies/detect.py`: rolling residual anomaly detection and report generation.
- `src/anomalies/explain.py`: deterministic anomaly categories and structured context.
- `app/api.py`: `/health`, `/metrics`, `/forecast`, and `/anomalies` endpoints.
- `app/dashboard.py`: Streamlit audit dashboard with forecast, risk, report, and anomaly views.
- `tests/`: focused tests for ingestion, validation, feature leakage, and anomaly logic.

Important gaps remain:

- API endpoints are missing `POST /predict`.
- Docker and a combined `make run` are not implemented.
- SHAP is optional via `.[explain]` and should wait until the model pipeline is stable.
- XGBoost is preferred, but training falls back to scikit-learn histogram gradient boosting when the native XGBoost/OpenMP runtime is unavailable.
- DuckDB is not currently a dependency; keep the first version pandas + Parquet unless query complexity justifies adding DuckDB.

## Data Scope

Start with a one-month smoke pull before fetching the full range. This catches EIA endpoint, pagination, timezone, and missingness issues cheaply.

Smoke range:

```bash
make data START=2024-07-01T00 END=2024-08-01T00
```

Target full range:

- Train: 2023-01-01 through 2024-12-31
- Validation: 2025-01-01 through 2025-06-30
- Test: 2025-07-01 through 2026-06-30

Do not shuffle time-series data.

Use CAISO only for the first version. Required EIA sources:

- Hourly regional operating data for actual demand, day-ahead forecast, net generation, and interchange.
- Hourly generation by fuel for solar, wind, natural gas, hydro, nuclear, and other available fuel categories.

## Feature Policy

Forecast-time model features may include:

- Official day-ahead forecast.
- Calendar features: hour, day of week, weekend flag, month, day of year, sine/cosine encodings.
- Historical demand lags: 1h, 2h, 24h, 48h, 168h.
- Historical rolling demand features: 24h mean/std and 168h mean.
- Forecast-minus-prior-demand features.
- Lagged grid-state features once the processed pipeline supports them.

Do not use same-hour actual demand, same-hour actual generation, or same-hour interchange as model inputs for a simulated day-ahead forecast. Same-hour observed grid fields may be used after the hour has happened for anomaly explanation.

## Modeling Plan

Baselines:

- Official forecast: `prediction = official_forecast_mw`.
- Same hour yesterday: `prediction[t] = demand[t - 24]`.
- Same hour last week: `prediction[t] = demand[t - 168]`.

Primary model:

- XGBoost residual regressor when the native runtime is available.
- Scikit-learn histogram gradient boosting fallback for local environments without `libomp`.
- Keep tuning small: depth, learning rate, estimators, subsample, and column sample.
- Save `artifacts/residual_model.joblib`, `artifacts/feature_schema.json`, and `reports/model_metrics.json`.

Evaluation metrics:

- MAE.
- RMSE.
- Mean bias.
- Official forecast MAE.
- Corrected forecast MAE.
- Percentage improvement over official forecast.

Add breakdowns after the main pipeline works:

- Hour of day.
- Month.
- Weekday versus weekend.
- Top 10% demand hours.
- Solar or wind ramp hours.

## Anomaly Plan

After corrected forecasts are saved, calculate:

```text
corrected_residual_mw = actual_demand_mw - corrected_forecast_mw
```

Flag anomalies using both:

- Rolling residual z-score.
- Minimum absolute residual threshold.
- Approximate top 1% residual magnitude cutoff.

Use deterministic categories:

- `demand_spike`.
- `demand_drop`.
- `renewable_ramp_event`.
- `import_dependence_event`.
- `generation_demand_imbalance_proxy`.

Call these operational anomalies, not outages or grid failures. Public aggregate data cannot prove equipment failures.

## API And Dashboard Plan

Current API endpoints:

- `GET /health`
- `GET /metrics`
- `GET /forecast?start=...&end=...`
- `GET /anomalies?limit=20`
- `GET /anomalies/{timestamp}`

Planned API endpoints:

- `POST /predict` only after a stable schema exists.

Dashboard sections:

- Overview metrics.
- Actual versus official versus corrected forecast.
- Residual and anomaly timeline.
- Ranked anomaly table.
- Event detail view with structured context.
- Model report with metric breakdowns and feature importance.

## Revised Execution Plan

### Milestone 1: Make The Pipeline End-To-End

- Confirm one-month EIA ingestion works.
- Use the processed-data builder to create `data/processed/model_frame.parquet`.
- Verify regional EIA series normalize into `actual_demand_mw`, `official_forecast_mw`, `net_generation_mw`, and `total_interchange_mw` on real smoke data.
- Verify fuel data pivots into columns such as `solar_mw`, `wind_mw`, `natural_gas_mw`, and `hydro_mw` on real smoke data.
- Add missing-hour handling reports after inspecting real EIA output.

### Milestone 2: Save Forecast Results

- Run training to write `data/processed/forecast_results.parquet`.
- Include actual, official, corrected forecast, predicted error, residuals, and split labels.
- Generate `reports/baseline_metrics.json` and `reports/model_metrics.json` from the same processed frame.
- Verify official forecast remains the primary comparison.

### Milestone 3: Complete Anomalies

- Run anomaly detection on test-period forecast results.
- Save `reports/top_anomalies.csv`.
- Add structured context fields to anomaly output.
- Add tests for anomaly sorting, thresholds, and category precedence.

### Milestone 4: Improve API And Dashboard

- Event-detail API endpoint is implemented.
- Dashboard now includes the forecast explorer, residual chart, anomaly table, and selected-event JSON.
- Dashboard now includes grouped model performance by month, peak-demand band, and calendar type.
- Health endpoint test is implemented.
- Remaining dashboard work: add a model report section with metric breakdowns and feature importance.

### Milestone 5: Package And Document

- Add `make train` and `make run`.
- Add a single `Dockerfile` if local execution is stable.
- Add CI with Ruff and pytest.
- Update README with limitations, reproduction commands, and demo flow.

## Commands

Set up the environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Fetch smoke data:

```bash
export EIA_API_KEY="your-key"
make data START=2024-07-01T00 END=2024-08-01T00
make process
```

Run checks:

```bash
make lint
make test
```

Run current model steps once processed data exists:

```bash
make baselines
make train
```

Run local apps:

```bash
uvicorn app.api:app --reload
streamlit run app/dashboard.py
```

## Explicit Non-Goals For This MVP

Do not add Kafka, Kubernetes, Spark, a graph neural network, a transformer, reinforcement learning, real PMU streaming, multiple balancing authorities, autonomous grid recommendations, or outage claims. These would increase complexity without improving the one-week demonstration.

The best next milestone is still simple: create a reliable processed model frame from one month of CAISO actual demand and official forecast data, then compute the official forecast MAE from that frame.
