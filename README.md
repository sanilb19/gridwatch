# GridCast CA

GridCast CA is a one-week MVP for correcting CAISO day-ahead electricity demand forecasts with EIA hourly grid data, then using corrected-forecast residuals to surface operational anomalies.

## Plan Edits

- Keep `forecast_time` features separate from `observed_after_hour` fields. Lagged demand and lagged generation are valid model inputs; same-hour actual generation is only valid for retrospective explanations.
- Treat "beat CAISO" as an analysis question, not a promise. The primary result is where residual learning improves or worsens the official forecast.
- Start with one month of data before pulling the full 2023-2026 range. This catches endpoint, timezone, and pagination issues cheaply.
- Use a single Dockerfile unless another service is added. Docker Compose is unnecessary for the one-container MVP.
- Defer SHAP until the residual model is stable. Deterministic anomaly context can ship first.

## Immediate Setup

1. Register for an EIA API key: https://www.eia.gov/opendata/register.php
2. Export it before ingestion:

```bash
export EIA_API_KEY="your-key"
```

3. Install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

4. Pull a one-month smoke dataset:

```bash
python -m src.data.fetch_eia --start 2024-07-01T00 --end 2024-08-01T00
```

## Commands

The Makefile uses `.venv/bin/python` automatically when the virtualenv exists.

```bash
make test
make data START=2024-07-01T00 END=2024-08-01T00
make process
make baselines
make train
make report
make anomalies
```

After raw data exists, `make pipeline` runs `process`, `baselines`, `train`, `report`, and `anomalies` in order.

Run the local dashboard:

```bash
make run-dashboard
```

See `DEMO_NOTES.md` for the current full-range result, demo sequence, and caveats.

## Current Scope

The scaffold currently includes repeatable EIA ingestion, raw-to-processed parquet assembly, raw-data validation, leakage-aware feature construction, chronological splits, naive baselines, residual model training, forecast result export, grouped performance reports, anomaly reporting, and tests for pagination, numeric parsing, validation, processing, anomalies, API behavior, and future-feature exclusion.
