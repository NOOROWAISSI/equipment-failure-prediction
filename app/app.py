import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import ARTIFACTS_DIR, RAW_DATA_DIR


@st.cache_resource
def load_model():
    return joblib.load(ARTIFACTS_DIR / "gaussian_nb_demo.joblib")


@st.cache_data
def load_example():
    file = RAW_DATA_DIR / "aps_failure_training_set.csv"
    row = pd.read_csv(file, skiprows=20, na_values="na", nrows=1)
    return row.drop(columns="class")


st.title("APS Failure Prediction")
st.write("Use the example truck or upload your own CSV readings.")

example = load_example()
uploaded = st.file_uploader("Upload a CSV file (optional)", type="csv")

if uploaded is None:
    readings = example
    st.write("Example truck loaded. Click Predict to try it.")
else:
    try:
        readings = pd.read_csv(uploaded, na_values=["na", "NA"])
    except (ValueError, UnicodeDecodeError):
        st.error("Could not read the CSV file.")
        st.stop()

missing = example.columns.difference(readings.columns)
if len(missing):
    st.error("Missing columns: " + ", ".join(missing))
    st.stop()

try:
    features = readings[example.columns].apply(pd.to_numeric, errors="raise")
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
    model = load_model()
    probabilities = model.predict_proba(features)
    labels = model.classes_[probabilities.argmax(axis=1)]
    positive_column = list(model.classes_).index(1)

    results = pd.DataFrame({
        "Truck": range(1, len(features) + 1),
        "Prediction": [
            "APS failure predicted" if label == 1 else "No APS failure predicted"
            for label in labels
        ],
        "Model probability of APS failure": [format(value, '.2e') for value in probabilities[:, positive_column]],
        "Missing readings": features.isna().sum(axis=1).to_numpy(),
    })
    st.dataframe(results, hide_index=True)
    st.caption("The model can make mistakes even when its probability is near 0 or 1.")