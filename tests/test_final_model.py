import numpy as np
from src.models.final_model import build_final_model, positive_scores, predict_at_threshold, THRESHOLD


class FixedScores:
    classes_ = np.array([0, 1])

    def predict_proba(self, X):
        p = np.array([0.08, 0.09, 0.10])
        return np.column_stack([1 - p, p])


def test_final_model_configuration():
    model = build_final_model().steps[-1][1]
    assert model.n_estimators == 100
    assert model.class_weight == "balanced"
    assert model.random_state == 42
    assert THRESHOLD == 0.09


def test_final_threshold_boundary():
    model = FixedScores()
    np.testing.assert_allclose(positive_scores(model, None), [0.08, 0.09, 0.10])
    np.testing.assert_array_equal(predict_at_threshold(model, None), [0, 1, 1])
