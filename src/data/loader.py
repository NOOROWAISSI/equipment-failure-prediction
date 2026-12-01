from pathlib import Path

import pandas as pd

from src.config import RAW_DATA_DIR


def load_dataset(path: Path) -> pd.DataFrame:
    """Read an APS CSV file and convert missing values to NaN."""
    df = pd.read_csv(path, skiprows=20, na_values="na")
    if "class" not in df.columns:
        raise ValueError("Missing class column")
    if not df["class"].isin(["neg", "pos"]).all():
        raise ValueError("Unexpected or missing class label")
    df["class"] = df["class"].map({"neg": 0, "pos": 1})
    return df


def load_training_data() -> pd.DataFrame:
    return load_dataset(RAW_DATA_DIR / "aps_failure_training_set.csv")


def load_test_data() -> pd.DataFrame:
    return load_dataset(RAW_DATA_DIR / "aps_failure_test_set.csv")


if __name__ == "__main__":
    train = load_training_data()
    print("Training shape:", train.shape)
    print("Class counts:")
    print(train["class"].value_counts())
