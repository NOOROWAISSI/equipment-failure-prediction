import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve
from sklearn.model_selection import cross_val_predict
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import RANDOM_STATE, RESULTS_DIR
from src.data.loader import load_training_data
from src.data.preprocessing import build_preprocessor, make_cv, split_training_data
from src.evaluation.metrics import evaluate_predictions


def choose_threshold(y, scores):
    fpr, tpr, thresholds = roc_curve(y, scores, drop_intermediate=False)
    fp = np.rint(fpr * (y == 0).sum()).astype(int)
    fn = np.rint((1 - tpr) * (y == 1).sum()).astype(int)
    costs = 10 * fp + 500 * fn

    # Thresholds are descending. A tie selects the higher threshold.
    best = int(np.argmin(costs))
    return float(thresholds[best]), int(costs[best])


def main():
    X, X_val, y, y_val = split_training_data(load_training_data())
    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest (balanced)": RandomForestClassifier(
            n_estimators=100, class_weight="balanced",
            random_state=RANDOM_STATE, n_jobs=-1,
        ),
        "Gaussian Naive Bayes": GaussianNB(var_smoothing=1e-9),
    }

    rows = []
    for name, model in models.items():
        print("Running:", name, flush=True)
        pipeline = make_pipeline(build_preprocessor(), model)
        cv_scores = cross_val_predict(
            pipeline, X, y, cv=make_cv(), method="predict_proba"
        )[:, 1]
        threshold, cv_cost = choose_threshold(y, cv_scores)

        pipeline.fit(X, y)
        val_scores = pipeline.predict_proba(X_val)[:, 1]
        default = evaluate_predictions(y_val, pipeline.predict(X_val), val_scores)
        tuned = evaluate_predictions(y_val, val_scores >= threshold, val_scores)
        rows.append({
            "model": name,
            "threshold": threshold,
            "cv_tuned_cost": cv_cost,
            "val_default_cost": default["cost"],
            "val_tuned_cost": tuned["cost"],
            "val_fp": tuned["fp"],
            "val_fn": tuned["fn"],
            "val_recall": tuned["recall"],
        })

    results = pd.DataFrame(rows).sort_values("val_tuned_cost")
    RESULTS_DIR.mkdir(exist_ok=True)
    results.to_csv(RESULTS_DIR / "jana_thresholds.csv", index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()