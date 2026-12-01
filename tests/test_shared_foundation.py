import numpy as np
import pandas as pd
import pytest

from src.data.loader import load_dataset
from src.data.preprocessing import build_preprocessor, make_cv, split_training_data
from src.evaluation.metrics import evaluate_predictions


def test_loader(tmp_path):
    path = tmp_path / "sample.csv"
    path.write_text("header\n" * 20 + "class,a,b\nneg,1,na\npos,2,3\n")
    df = load_dataset(path)
    assert df["class"].tolist() == [0, 1]
    assert pd.isna(df.loc[0, "b"])


def test_split_is_reproducible_and_stratified():
    df = pd.DataFrame({"a": range(100), "class": [0] * 80 + [1] * 20})
    x_train, x_val, y_train, y_val = split_training_data(df)
    assert len(x_train) == 80 and len(x_val) == 20
    assert set(x_train.index).isdisjoint(x_val.index)
    assert y_train.sum() == 16 and y_val.sum() == 4
    assert "class" not in x_train.columns
    assert x_train.equals(split_training_data(df)[0])


def test_preprocessing_uses_training_statistics():
    train = pd.DataFrame({"a": [1., 3., np.nan, 5.],
                          "constant": [2.] * 4,
                          "missing": [np.nan, np.nan, np.nan, 9.]})
    val = pd.DataFrame({"a": [np.nan, 100.],
                        "constant": [8., 9.],
                        "missing": [1., 2.]})
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(train)
    assert transformed.shape == (4, 1)
    np.testing.assert_allclose(preprocessor.transform(val), [[3.], [100.]])
    assert not np.isnan(transformed).any()


def test_scaling_uses_training_statistics():
    train = pd.DataFrame({"a": [1., 3., 5.]})
    val = pd.DataFrame({"a": [10.]})
    preprocessor = build_preprocessor(scale=True)
    transformed = preprocessor.fit_transform(train)
    assert transformed.mean() == pytest.approx(0)
    assert transformed.std() == pytest.approx(1)
    assert preprocessor.transform(val)[0, 0] == pytest.approx(7 / np.std([1, 3, 5]))


def test_cross_validation_stratification():
    X = np.arange(100).reshape(-1, 1)
    y = np.array([0] * 80 + [1] * 20)
    for train_idx, val_idx in make_cv().split(X, y):
        assert len(set(train_idx) & set(val_idx)) == 0
        assert y[val_idx].sum() == 4


def test_metrics_and_cost():
    result = evaluate_predictions([0, 0, 1, 1], [0, 1, 0, 1],
                                  [0.1, 0.7, 0.3, 0.9])
    assert (result["tn"], result["fp"], result["fn"], result["tp"]) == (1, 1, 1, 1)
    for key in ("accuracy", "precision", "recall", "f1"):
        assert result[key] == pytest.approx(0.5)
    assert result["roc_auc"] == pytest.approx(0.75)
    assert result["cost"] == 510


def test_metrics_without_positive_predictions():
    result = evaluate_predictions([0, 1], [0, 0])
    assert result["precision"] == 0
    assert result["recall"] == 0
    assert result["cost"] == 500
    assert result["roc_auc"] is None
