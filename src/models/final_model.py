from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline

from src.config import RANDOM_STATE
from src.data.preprocessing import build_preprocessor

# Selected from the compared validation configurations, not the test set.
THRESHOLD = 0.09


def build_final_model():
    return make_pipeline(
        build_preprocessor(),
        RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    )


def positive_scores(model, X):
    return model.predict_proba(X)[:, list(model.classes_).index(1)]


def predict_at_threshold(model, X):
    return (positive_scores(model, X) >= THRESHOLD).astype(int)
