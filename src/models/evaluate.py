"""Forecast evaluation metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def regression_metrics(actual: pd.Series, predicted: pd.Series) -> dict[str, float]:
    errors = actual - predicted
    return {
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(np.square(errors)))),
        "bias": float(np.mean(errors)),
    }


def improvement_pct(baseline_mae: float, candidate_mae: float) -> float:
    if baseline_mae == 0:
        return 0.0
    return float((baseline_mae - candidate_mae) / baseline_mae * 100)

