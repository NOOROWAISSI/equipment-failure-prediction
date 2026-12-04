import numpy as np
import pytest

from experiments.noor.threshold_analysis import choose_threshold, compare_thresholds


def test_threshold_minimizes_cost():
    y = [0, 1, 0, 1]
    scores = [0.1, 0.2, 0.3, 0.4]
    result = compare_thresholds(y, scores, 0.5)
    assert result.loc[0, "cost"] == 1000
    assert result.loc[1, "cost"] == 10
    assert result.loc[1, "threshold"] == pytest.approx(0.2)


def test_tied_scores_are_grouped():
    y = [0, 1, 0, 1]
    scores = [0.8, 0.8, 0.1, 0.8]
    assert choose_threshold(y, scores) == pytest.approx(0.8)


def test_threshold_can_predict_no_positives():
    assert choose_threshold([0, 0], [0.1, 0.2]) > 0.2


def test_invalid_scores():
    with pytest.raises(ValueError):
        choose_threshold([0, 1], [0.1, np.nan])
