
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import ARTIFACTS_DIR, RAW_DATA_DIR
from src.models.final_model import (
    THRESHOLD,
    positive_scores,
    predict_at_threshold,
)


@st.cache_resource
def load_model():
    return joblib.load(ARTIFACTS_DIR / "final_model.joblib")


@st.cache_data
def load_example():
    file = RAW_DATA_DIR / "aps_failure_training_set.csv"
    row = pd.read_csv(file, skiprows=20, na_values="na", nrows=1)
    return row.drop(columns="class")


st.title("APS Failure Prediction")
st.write("Use the example truck or upload your own CSV readings.")

st.caption(
    f"Model: Balanced Random Forest | "
    f"Decision threshold: {THRESHOLD:.2f}"
)

example = load_example()
uploaded = st.file_uploader(
    "Upload a CSV file (optional)",
    type="csv"
)

if uploaded is None:
    readings = example
    st.write("Example truck loaded. Click Predict to try it.")
else:
    try:
        readings = pd.read_csv(
            uploaded,
            na_values=["na", "NA"]
        )
    except (ValueError, UnicodeDecodeError):
        st.error("Could not read the CSV file.")
        st.stop()

missing = example.columns.difference(readings.columns)

if len(missing):
    st.error("Missing columns: " + ", ".join(missing))
    st.stop()

try:
    features = readings[example.columns].apply(
        pd.to_numeric,
        errors="raise"
    )
except ValueError:
    st.error("Use numbers for readings. Leave missing values blank.")
    st.stop()

if features.empty or features.isna().all(axis=1).any():
    st.error("Each truck needs at least one reading.")
    st.stop()

if features.isin([float("inf"), float("-inf")]).any().any():
    st.error("Readings must be finite numbers.")
    st.stop()

if st.button("Predict"):
    try:
        model = load_model()
    except FileNotFoundError:
        st.error(
            "Model not found. Run "
            "python -m experiments.prepare_demo_model first."
        )
        st.stop()

    scores = positive_scores(model, features)
    labels = predict_at_threshold(model, features)

    results = pd.DataFrame({
        "Truck": range(1, len(features) + 1),
        "Prediction": [
            "APS failure predicted"
            if label == 1
            else "No APS failure predicted"
            for label in labels
        ],
        "Model probability of APS failure": [
            format(value, ".2%") for value in scores
        ],
        "Missing readings": features.isna().sum(axis=1).to_numpy(),
    })

    st.dataframe(results, hide_index=True)

    st.caption(
        f"A failure alert is generated when the model score "
        f"is at least {THRESHOLD:.0%}."
    )

    st.caption(
        "Model scores are not guaranteed failure probabilities. "
        "Predictions should support, not replace, technical inspection."
    )
