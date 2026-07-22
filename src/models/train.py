"""Train the XGBoost residual correction model."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.features.build_features import (
    assert_no_observed_after_hour_features,
    build_model_frame,
    forecast_feature_columns,
)
from src.models.evaluate import improvement_pct, regression_metrics


TRAIN_END = pd.Timestamp("2025-01-01T00:00:00Z")
VALIDATION_END = pd.Timestamp("2025-07-01T00:00:00Z")
MIN_FRACTIONAL_SPLIT_ROWS = 30


def chronological_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    work = df.sort_values("period")
    train = work[work["period"] < TRAIN_END]
    validation = work[(work["period"] >= TRAIN_END) & (work["period"] < VALIDATION_END)]
    test = work[work["period"] >= VALIDATION_END]
    if train.empty or validation.empty:
        if len(work) < MIN_FRACTIONAL_SPLIT_ROWS:
            return train, validation, test
        train_end = int(len(work) * 0.7)
        validation_end = int(len(work) * 0.85)
        train = work.iloc[:train_end]
        validation = work.iloc[train_end:validation_end]
        test = work.iloc[validation_end:]
    return train, validation, test


def add_split_labels(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    train, validation, test = chronological_split(work)
    work["split"] = "unused"
    work.loc[train.index, "split"] = "train"
    work.loc[validation.index, "split"] = "validation"
    work.loc[test.index, "split"] = "test"
    return work


def _new_residual_model() -> tuple[object, str]:
    try:
        from xgboost import XGBRegressor

        model = XGBRegressor(
            objective="reg:squarederror",
            n_estimators=300,
            max_depth=4,
            learning_rate=0.04,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
        )
        return model, "xgboost"
    except Exception:
        return (
            HistGradientBoostingRegressor(
                max_iter=300,
                max_leaf_nodes=16,
                learning_rate=0.04,
                random_state=42,
            ),
            "hist_gradient_boosting",
        )


def train_residual_model(df: pd.DataFrame) -> tuple[object, dict[str, object]]:
    model_frame = build_model_frame(df)
    features = forecast_feature_columns(model_frame)
    assert_no_observed_after_hour_features(features)
    model_frame = model_frame.dropna(subset=features + ["forecast_error_mw"])

    train, validation, test = chronological_split(model_frame)
    if train.empty or validation.empty:
        raise ValueError("Need non-empty chronological train and validation splits.")

    model, model_type = _new_residual_model()
    if model_type == "xgboost":
        model.fit(
            train[features],
            train["forecast_error_mw"],
            eval_set=[(validation[features], validation["forecast_error_mw"])],
            verbose=False,
        )
    else:
        model.fit(train[features], train["forecast_error_mw"])

    metrics: dict[str, object] = {
        "features": features,
        "model_type": model_type,
        "split_rows": {
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
        },
        "validation_residual_rmse": float(
            np.sqrt(
                np.mean(
                    np.square(validation["forecast_error_mw"] - model.predict(validation[features]))
                )
            )
        ),
    }

    if not test.empty:
        test_predictions = test["official_forecast_mw"] + model.predict(test[features])
        official = regression_metrics(test["actual_demand_mw"], test["official_forecast_mw"])
        corrected = regression_metrics(test["actual_demand_mw"], test_predictions)
        metrics["test"] = {
            "official": official,
            "corrected": corrected,
            "mae_improvement_pct": improvement_pct(official["mae"], corrected["mae"]),
            "residual_mae": float(
                np.mean(np.abs(test["forecast_error_mw"] - model.predict(test[features])))
            ),
        }

    return model, metrics


def build_forecast_results(df: pd.DataFrame, model: object, features: list[str]) -> pd.DataFrame:
    model_frame = build_model_frame(df).dropna(subset=features + ["forecast_error_mw"]).copy()
    assert_no_observed_after_hour_features(features)
    model_frame["predicted_forecast_error_mw"] = model.predict(model_frame[features])
    model_frame["corrected_forecast_mw"] = (
        model_frame["official_forecast_mw"] + model_frame["predicted_forecast_error_mw"]
    )
    model_frame["official_residual_mw"] = (
        model_frame["actual_demand_mw"] - model_frame["official_forecast_mw"]
    )
    model_frame["corrected_residual_mw"] = (
        model_frame["actual_demand_mw"] - model_frame["corrected_forecast_mw"]
    )
    return add_split_labels(model_frame)


def main() -> None:
    input_path = Path("data/processed/model_frame.parquet")
    if not input_path.exists():
        raise SystemExit(f"Missing {input_path}; create a processed model frame first.")

    input_frame = pd.read_parquet(input_path)
    model, metrics = train_residual_model(input_frame)
    forecast_results = build_forecast_results(input_frame, model, metrics["features"])
    Path("artifacts").mkdir(exist_ok=True)
    Path("reports").mkdir(exist_ok=True)
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    joblib.dump(model, "artifacts/residual_model.joblib")
    Path("artifacts/feature_schema.json").write_text(
        json.dumps({"features": metrics["features"]}, indent=2) + "\n"
    )
    forecast_results.to_parquet("data/processed/forecast_results.parquet", index=False)
    Path("reports/model_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
