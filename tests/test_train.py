from __future__ import annotations

import pandas as pd

from src.models.train import add_split_labels, chronological_split


def test_chronological_split_falls_back_for_smoke_data():
    df = pd.DataFrame(
        {
            "period": pd.date_range("2024-07-01", periods=100, freq="h", tz="UTC"),
            "value": range(100),
        }
    )

    train, validation, test = chronological_split(df)

    assert len(train) == 70
    assert len(validation) == 15
    assert len(test) == 15
    assert train["period"].max() < validation["period"].min()
    assert validation["period"].max() < test["period"].min()


def test_add_split_labels_matches_chronological_split():
    df = pd.DataFrame(
        {
            "period": pd.date_range("2024-07-01", periods=100, freq="h", tz="UTC"),
            "value": range(100),
        }
    )

    labeled = add_split_labels(df)

    assert labeled["split"].value_counts().to_dict() == {
        "train": 70,
        "validation": 15,
        "test": 15,
    }
