from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import RANDOM_STATE


class MissingFeatureFilter(BaseEstimator, TransformerMixin):
    def __init__(self, max_missing=0.5):
        self.max_missing = max_missing

    def fit(self, X, y=None):
        self.columns_ = X.columns[X.isna().mean() <= self.max_missing].tolist()
        if not self.columns_:
            raise ValueError("No features remain after missing-value filtering")
        return self

    def transform(self, X):
        return X.loc[:, self.columns_]


def split_training_data(df):
    X = df.drop(columns="class")
    y = df["class"]
    return train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )


def make_cv():
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def build_preprocessor(scale=False, max_missing=0.5):
    steps = [
        ("missing_features", MissingFeatureFilter(max_missing=max_missing)),
        ("imputer", SimpleImputer(strategy="median")),
        ("constant_features", VarianceThreshold()),
    ]
    if scale:
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps)


if __name__ == "__main__":
    from src.data.loader import load_training_data

    X_train, X_val, y_train, y_val = split_training_data(load_training_data())
    preprocessor = build_preprocessor()
    train = preprocessor.fit_transform(X_train)
    val = preprocessor.transform(X_val)
    print("Training shape:", train.shape)
    print("Validation shape:", val.shape)
    print("Training class counts:", y_train.value_counts().to_dict())
    print("Validation class counts:", y_val.value_counts().to_dict())
    print("Missing values after preprocessing:", int(__import__("numpy").isnan(train).sum()))
