from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from src.data.preprocessing import build_preprocessor


def build_knn(n_neighbors=5, scale=True):
    return Pipeline([
        ("preprocessing", build_preprocessor(scale=scale)),
        ("model", KNeighborsClassifier(n_neighbors=n_neighbors, algorithm="brute")),
    ])
