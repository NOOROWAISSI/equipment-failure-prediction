"""Compare Noor's classifiers using thresholds chosen on training folds."""
import argparse
import pandas as pd
from sklearn.model_selection import cross_val_predict
from src.config import RESULTS_DIR
from src.data.loader import load_training_data
from src.data.preprocessing import split_training_data, make_cv
from src.models.knn import build_knn
from src.models.logistic_regression import build_logistic_regression
from src.models.svm import build_svm
from src.evaluation.metrics import evaluate_predictions
from experiments.noor.threshold_analysis import choose_threshold
from experiments.noor.run_experiments import scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["knn", "logistic", "svm"])
    args = parser.parse_args()
    X, V, y, v = split_training_data(load_training_data())
    # Evaluate the scaled defaults and previously selected CV settings.
    models = {
        "knn_scaled": build_knn(),
        "knn_tuned": build_knn(n_neighbors=1),
        "logistic_scaled": build_logistic_regression(C=1),
        "svm_scaled": build_svm(C=1),
        "svm_tuned": build_svm(C=10),
    }
    out = RESULTS_DIR / "noor" / "cv_thresholds"
    out.mkdir(parents=True, exist_ok=True)
    for name, model in models.items():
        if args.model and not name.startswith(args.model + "_"):
            continue
        print("Cross-validation:", name, flush=True)
        method = "decision_function" if hasattr(model, "decision_function") else "predict_proba"
        cv_scores = cross_val_predict(model, X, y, cv=make_cv(), method=method, n_jobs=1)
        if method == "predict_proba":
            cv_scores = cv_scores[:, 1]
        threshold = choose_threshold(y, cv_scores)
        cv_cost = evaluate_predictions(y, cv_scores >= threshold, cv_scores)["cost"]
        model.fit(X, y)
        val_scores = scores(model, V)
        default = evaluate_predictions(v, model.predict(V), val_scores)
        tuned = evaluate_predictions(v, val_scores >= threshold, val_scores)
        row = dict(experiment=name, threshold=threshold, cv_cost=cv_cost,
                   default_cost=default["cost"], **tuned)
        pd.DataFrame([row]).to_csv(out / (name + ".csv"), index=False)
        print(row, flush=True)


if __name__ == "__main__":
    main()
