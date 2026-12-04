from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from src.data.preprocessing import build_preprocessor
from src.config import RANDOM_STATE


def build_logistic_regression(C=1.0, scale=True):
    return Pipeline([
        ("preprocessing", build_preprocessor(scale=scale)),
        ("model", LogisticRegression(C=C, max_iter=2000, random_state=RANDOM_STATE)),
    ])
