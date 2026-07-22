.PHONY: data process baselines fix-libomp train report anomalies pipeline run-api run-dashboard test lint

PYTHON ?= $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python; fi)
START ?= 2024-07-01T00
END ?= 2024-08-01T00

data:
	$(PYTHON) -m src.data.fetch_eia --start $(START) --end $(END)

process:
	$(PYTHON) -m src.data.process

baselines:
	$(PYTHON) -m src.models.baselines

fix-libomp:
	$(PYTHON) scripts/fix_xgboost_libomp.py

train: fix-libomp
	$(PYTHON) -m src.models.train

report:
	$(PYTHON) -m src.models.evaluate

anomalies:
	$(PYTHON) -m src.anomalies.detect

pipeline: process baselines train report anomalies

run-api:
	$(PYTHON) -m uvicorn app.api:app --reload

run-dashboard:
	$(PYTHON) -m streamlit run app/dashboard.py

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check .
