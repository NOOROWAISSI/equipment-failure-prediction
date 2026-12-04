"""Compare a majority baseline and an untuned tree on the shared validation split."""

import json

from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import RANDOM_STATE, RESULTS_DIR
from src.data.loader import load_training_data
from src.data.preprocessing import build_preprocessor, split_training_data
from src.evaluation.metrics import evaluate_predictions


def main():
    X_train, X_val, y_train, y_val = split_training_data(load_training_data())
    models = {
        "majority_baseline": DummyClassifier(strategy="most_frequent"),
        "decision_tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
    }
    results = {}
    for name, model in models.items():
        pipeline = Pipeline([("preprocessing", build_preprocessor()), ("model", model)])
        pipeline.fit(X_train, y_train)
        results[name] = {}
        for split, X, y in [("train", X_train, y_train), ("validation", X_val, y_val)]:
            results[name][split] = evaluate_predictions(
                y, pipeline.predict(X), pipeline.predict_proba(X)[:, 1]
            )

    output = json.dumps(results, indent=2)
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "baseline_tree.json").write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
