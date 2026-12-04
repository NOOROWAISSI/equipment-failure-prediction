from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from src.data.preprocessing import build_preprocessor


def build_pca_preprocessor(n_components=0.95):
    return Pipeline([
        ("preprocessing", build_preprocessor(scale=True)),
        ("pca", PCA(n_components=n_components)),
    ])
