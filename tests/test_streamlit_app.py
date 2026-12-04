
from pathlib import Path

import joblib
import pandas as pd
import pytest
import streamlit as st
from sklearn.dummy import DummyClassifier
from streamlit.testing.v1 import AppTest

from src import config
from src.models.final_model import (
    THRESHOLD,
    predict_at_threshold,
)


@pytest.mark.parametrize(
    "score, expected_text",
    [
        (0.00, "No APS failure predicted"),
        (0.08, "No APS failure predicted"),
        (0.09, "APS failure predicted"),
        (0.10, "APS failure predicted"),
        (0.90, "APS failure predicted"),
        (1.00, "APS failure predicted"),
    ],
)
def test_example_prediction(
    tmp_path, monkeypatch, score, expected_text
):
    monkeypatch.setattr(config, "RAW_DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "ARTIFACTS_DIR", tmp_path)

    st.cache_data.clear()
    st.cache_resource.clear()

    csv_path = tmp_path / "aps_failure_training_set.csv"

    csv_path.write_text(
        "header\n" * 20
        + "class,aa_000,ab_000\nneg,10,na\n",
        encoding="utf-8",
    )

    features = pd.DataFrame({
        "aa_000": [10, 20],
        "ab_000": [1, 2],
    })

    model = DummyClassifier(strategy="prior")
    model.fit(features, [0, 1])

    model.class_prior_ = pd.Series(
        [1 - score, score]
    ).to_numpy()

    joblib.dump(
        model,
        tmp_path / "final_model.joblib"
    )

    app_path = (
        Path(__file__).resolve().parents[1]
        / "app"
        / "app.py"
    )

    app = AppTest.from_file(str(app_path)).run()

    assert not app.exception

    app.button[0].click().run()

    assert not app.exception

    result = app.dataframe[0].value

    assert len(result) == 1
    assert result.iloc[0]["Prediction"] == expected_text
    assert result.iloc[0]["Missing readings"] == 1


def test_final_threshold():
    assert THRESHOLD == 0.09


def test_threshold_boundary():
    features = pd.DataFrame({
        "sensor": [10, 20]
    })

    model = DummyClassifier(strategy="prior")
    model.fit(features, [0, 1])

    for score, expected in [
        (0.089, 0),
        (0.09, 1),
        (0.091, 1),
    ]:
        model.class_prior_ = pd.Series(
            [1 - score, score]
        ).to_numpy()

        predictions = predict_at_threshold(
            model, features
        )

        assert predictions.tolist() == [
            expected, expected
        ]
