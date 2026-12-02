from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from src.data.preprocessing import build_preprocessor


def build_svm(C=1.0, scale=True, kernel="rbf"):
    return Pipeline([
        ("preprocessing", build_preprocessor(scale=scale)),
        ("model", SVC(C=C, kernel=kernel, cache_size=512)),
    ])
