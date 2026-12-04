import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


class ScratchKNN(ClassifierMixin, BaseEstimator):
    def __init__(self, n_neighbors=5, batch_size=32):
        self.n_neighbors = n_neighbors
        self.batch_size = batch_size

    def fit(self, X, y):
        self.X_train_ = np.asarray(X, dtype=float)
        self.y_train_ = np.asarray(y)
        self.classes_ = np.unique(self.y_train_)
        if not 1 <= self.n_neighbors <= len(self.X_train_):
            raise ValueError("Invalid number of neighbors")
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        result = []
        norms = np.sum(self.X_train_ ** 2, axis=1)
        for start in range(0, len(X), self.batch_size):
            batch = X[start:start + self.batch_size]
            distances = np.maximum(np.sum(batch ** 2, axis=1)[:, None]
                                   + norms - 2 * batch @ self.X_train_.T, 0)
            indices = np.argsort(distances, axis=1, kind="stable")[:, :self.n_neighbors]
            labels = self.y_train_[indices]
            result.append(np.column_stack([(labels == c).mean(axis=1) for c in self.classes_]))
        return np.vstack(result)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
