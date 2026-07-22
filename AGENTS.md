# Repository Guidelines

## Project Structure & Module Organization

GridWatch CA is a Python 3.12 project for auditing CAISO day-ahead demand forecast reliability with DOE/EIA hourly grid data. Core package code lives in `src/`: `src/data/` handles EIA ingestion and validation, `src/features/` builds leakage-aware model frames, `src/models/` contains baselines, residual correction, and risk reports, and `src/anomalies/` detects and explains forecast misses. Application entry points live in `app/` (`api.py` for FastAPI, `dashboard.py` for Streamlit). Tests are in `tests/` and mirror the source areas. Generated datasets, model outputs, and summaries belong in `data/`, `artifacts/`, and `reports/`; avoid committing large generated files unless they are intentionally curated.

## Build, Test, and Development Commands

Create a local environment and install development tools:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Use `make test` or `python -m pytest` to run the test suite. Use `make lint` to run Ruff checks. Fetch a smoke dataset with `make data START=2024-07-01T00 END=2024-08-01T00`; this requires `EIA_API_KEY` in the environment. Run baseline metrics with `make baselines`. For local services, use `uvicorn app.api:app --reload` or `streamlit run app/dashboard.py`.

## Coding Style & Naming Conventions

Follow Ruff’s configured Python 3.12 style with a 100-character line length. Use 4-space indentation, type annotations for public functions, and concise module docstrings for entry-point modules. Prefer explicit names that preserve domain meaning, such as `official_forecast_mw`, `actual_demand_mw`, and `forecast_error_mw`. Keep feature names clear about timing; same-hour observed fields must not be used as forecast-time model inputs.

## Testing Guidelines

Tests use pytest and should be named `test_<behavior>.py` or `test_<specific_behavior>` inside an existing test module. Add focused tests for ingestion parsing, validation failures, feature leakage guards, model output shape, and anomaly ranking logic when those areas change. Run `make test` before submitting changes; use `python -m pytest tests/test_features.py` for a narrower loop.

## Commit & Pull Request Guidelines

This repository currently has no commit history, so use short, imperative commit messages such as `Add leakage guard for fuel features` or `Update EIA pagination tests`. Pull requests should describe the data/model behavior changed, list commands run, and call out any generated artifacts or required environment variables. Link related issues when available and include screenshots only for dashboard or API-response presentation changes.

## Security & Configuration Tips

Do not commit API keys, `.venv/`, cache directories, or raw credentials. Export `EIA_API_KEY` locally before ingestion, and keep generated raw data out of commits unless needed for a small reproducible fixture.
