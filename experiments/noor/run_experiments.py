import argparse
import time
import warnings
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from experiments.noor.threshold_analysis import compare_thresholds
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from src.config import RESULTS_DIR, RANDOM_STATE
from src.data.loader import load_training_data
from src.data.preprocessing import split_training_data, build_preprocessor, make_cv
from src.data.feature_selection import build_pca_preprocessor
from src.models.knn import build_knn
from src.models.knn_scratch import ScratchKNN
from src.models.logistic_regression import build_logistic_regression
from src.models.svm import build_svm
from src.evaluation.metrics import evaluate_predictions


def scores(model, X):
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return model.predict_proba(X)[:, 1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Smoke run on stratified subsets")
    args = parser.parse_args()
    X, V, y, v = split_training_data(load_training_data())
    if args.quick:
        X, _, y, _ = train_test_split(X, y, train_size=6000, stratify=y, random_state=RANDOM_STATE)
        V, _, v, _ = train_test_split(V, v, train_size=2000, stratify=v, random_state=RANDOM_STATE)
    out = RESULTS_DIR / "noor" / ("quick" if args.quick else "full")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    threshold_rows = []

    def run(name, model):
        start = time.perf_counter()
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model.fit(X, y)
            score = scores(model, V)
            result = evaluate_predictions(v, model.predict(V), score)
            messages = " | ".join(dict.fromkeys(str(w.message) for w in caught))
            rows.append(dict(experiment=name, status="ok", seconds=time.perf_counter()-start,
                             warnings=messages, **result))
            cutoff = 0.0 if hasattr(model, "decision_function") else 0.5
            comparison = compare_thresholds(v, score, cutoff)
            comparison.insert(0, "experiment", name)
            threshold_rows.append(comparison)
            pd.concat(threshold_rows, ignore_index=True).to_csv(out / "threshold_metrics.csv", index=False)
        except Exception as exc:
            rows.append(dict(experiment=name, status="failed", error=str(exc)))
        pd.DataFrame(rows).to_csv(out / "validation_metrics.csv", index=False)
        print(rows[-1], flush=True)

    models = {"knn": build_knn(), "logistic": build_logistic_regression(), "svm": build_svm()}
    for name, model in models.items():
        run(name + "_scaled", clone(model))
        raw = clone(model).set_params(preprocessing=build_preprocessor(scale=False))
        run(name + "_raw", raw)
        run(name + "_pca", clone(model).set_params(preprocessing=build_pca_preprocessor()))
    # Same fitted preprocessing and inputs for the two KNN implementations.
    prep = build_preprocessor(scale=True)
    A, B = prep.fit_transform(X), prep.transform(V)
    a = ScratchKNN().fit(A, y)
    b = KNeighborsClassifier(n_neighbors=5, algorithm="brute").fit(A, y)
    p, q = a.predict(B), b.predict(B)
    pd.DataFrame({"scratch": p, "library": q}).to_csv(out / "knn_comparison.csv", index=False)
    print("KNN prediction agreement:", (p == q).mean(), flush=True)

    grids = {"knn": {"model__n_neighbors": [1, 5, 15, 35]},
             "logistic": {"model__C": [0.01, 0.1, 1, 10]},
             "svm": {"model__C": [0.1, 1, 10]}}
    for name, model in models.items():
        search = GridSearchCV(model, grids[name], cv=make_cv(), scoring="f1",
                              return_train_score=True, n_jobs=1)
        run(name + "_tuned", search)
        if hasattr(search, "cv_results_"):
            cv = pd.DataFrame(search.cv_results_)
            cv.to_csv(out / (name + "_cv.csv"), index=False)
            param = next(iter(grids[name]))
            x = range(len(cv))
            fig, ax = plt.subplots()
            ax.plot(x, cv["mean_train_score"], marker="o", label="Training F1")
            ax.plot(x, cv["mean_test_score"], marker="o", label="CV F1")
            ax.set_xticks(list(x), [str(p[param]) for p in cv["params"]])
            ax.set(xlabel=param, ylabel="F1", title=name + " complexity experiment")
            ax.legend()
            fig.tight_layout()
            fig.savefig(out / (name + "_learning_curve.png"), dpi=150)
            plt.close(fig)

    if threshold_rows:
        table = pd.concat(threshold_rows, ignore_index=True)
        costs = table.pivot(index="experiment", columns="setting", values="cost")
        ax = costs.plot.bar(figsize=(12, 5), title="Validation cost: default vs selected threshold")
        ax.set_ylabel("Error cost")
        ax.figure.tight_layout()
        ax.figure.savefig(out / "threshold_cost.png", dpi=150)
        plt.close(ax.figure)
    valid = pd.DataFrame(rows)
    valid = valid[valid["status"] == "ok"]
    if not valid.empty:
        ax = valid.set_index("experiment")[["precision", "recall", "f1", "roc_auc"]].plot.bar(figsize=(12, 5))
        ax.set_ylabel("Score")
        ax.figure.tight_layout()
        ax.figure.savefig(out / "model_comparison.png", dpi=150)
        plt.close(ax.figure)


if __name__ == "__main__":
    main()
