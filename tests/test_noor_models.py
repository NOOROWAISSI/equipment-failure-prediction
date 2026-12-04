import numpy as np
import pandas as pd
import pytest
from sklearn.neighbors import KNeighborsClassifier
from src.models.knn_scratch import ScratchKNN
from src.models.knn import build_knn
from src.models.logistic_regression import build_logistic_regression
from src.models.svm import build_svm
from src.data.feature_selection import build_pca_preprocessor


def test_scratch_matches_library():
    X = np.array([[0., 0.], [1., 0.], [2., 0.], [8., 1.], [9., 1.], [11., 1.]])
    y = np.array([0, 0, 0, 1, 1, 1])
    Q = np.array([[0.2, 0.], [9.2, 1.], [4., 0.]])
    for k in (1, 3, 5):
        a = ScratchKNN(k, batch_size=2).fit(X, y)
        b = KNeighborsClassifier(n_neighbors=k, algorithm="brute").fit(X, y)
        np.testing.assert_array_equal(a.predict(Q), b.predict(Q))
        np.testing.assert_allclose(a.predict_proba(Q), b.predict_proba(Q))


@pytest.mark.parametrize("factory", [build_knn, build_logistic_regression, build_svm])
def test_model_pipeline(factory):
    X = pd.DataFrame({"a": [0., 1., 2., 3., 7., 8., 9., 10.],
                      "b": [1., 2., np.nan, 3., 6., 7., 8., 9.]})
    y = [0, 0, 0, 0, 1, 1, 1, 1]
    model = factory().fit(X, y)
    assert len(model.predict(X)) == len(y)


def test_pca():
    X = pd.DataFrame({"a": [1., 2., 3., 4.], "b": [2., 4., 6., 8.]})
    assert build_pca_preprocessor().fit_transform(X).shape == (4, 1)
