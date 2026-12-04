from pathlib import Path

import joblib
import pandas as pd
import pytest
import streamlit as st
from sklearn.dummy import DummyClassifier
from streamlit.testing.v1 import AppTest

from src import config


@pytest.mark.parametrize(
    "label, expected_text",
    [
        (0, "No APS failure predicted"),
        (1, "APS failure predicted"),
    ],
)
def test_example_prediction(tmp_path, monkeypatch, label, expected_text):
    monkeypatch.setattr(config, "RAW_DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "ARTIFACTS_DIR", tmp_path)
    st.cache_data.clear()
    st.cache_resource.clear()

    # Match the APS CSV layout expected by the app.
    csv_path = tmp_path / "aps_failure_training_set.csv"
    csv_path.write_text(
        "header\n" * 20 + "class,aa_000,ab_000\nneg,10,na\n",
        encoding="utf-8",
    )

    features = pd.DataFrame({"aa_000": [10, 20], "ab_000": [1, 2]})
    model = DummyClassifier(strategy="constant", constant=label)
    model.fit(features, [0, 1])
    joblib.dump(model, tmp_path / "gaussian_nb_demo.joblib")

    app_path = Path(__file__).resolve().parents[1] / "app" / "app.py"
    app = AppTest.from_file(str(app_path)).run()
    assert not app.exception

    app.button[0].click().run()
    assert not app.exception
    result = app.dataframe[0].value
    assert len(result) == 1
    assert result.iloc[0]["Prediction"] == expected_text
    assert result.iloc[0]["Missing readings"] == 1