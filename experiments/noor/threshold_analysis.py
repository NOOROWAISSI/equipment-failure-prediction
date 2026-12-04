import numpy as np
import pandas as pd

from src.evaluation.metrics import evaluate_predictions


def choose_threshold(y_true, scores):
    """Find a threshold with minimum validation error cost."""
    y = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    if len(y) == 0 or y.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError("Expected matching non-empty labels and finite scores")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Expected binary labels")

    # Sort from highest to lowest score. Include tied scores together.
    order = np.argsort(-scores, kind="stable")
    s, labels = scores[order], y[order]
    ends = np.r_[np.flatnonzero(s[:-1] != s[1:]), len(s) - 1]
    tp = np.cumsum(labels)[ends]
    fp = ends + 1 - tp
    fn = labels.sum() - tp
    thresholds = np.r_[np.nextafter(s[0], np.inf), s[ends]]
    costs = np.r_[500 * labels.sum(), 10 * fp + 500 * fn]
    best = int(np.argmin(costs))
    return float(thresholds[best])


def compare_thresholds(y_true, scores, default_threshold):
    threshold = choose_threshold(y_true, scores)
    rows = []
    for name, cutoff in [("default", default_threshold), ("selected", threshold)]:
        prediction = (np.asarray(scores) >= cutoff).astype(int)
        rows.append(dict(setting=name, threshold=cutoff,
                         **evaluate_predictions(y_true, prediction, scores)))
    return pd.DataFrame(rows)
