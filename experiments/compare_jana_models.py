import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import RANDOM_STATE, RESULTS_DIR
from src.data.loader import load_training_data
from src.data.preprocessing import build_preprocessor, split_training_data
from src.evaluation.metrics import evaluate_predictions


def main():
    X_train, X_val, y_train, y_val = split_training_data(load_training_data())

    models = {
        "Majority baseline": DummyClassifier(strategy="most_frequent"),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest (balanced)": RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Gaussian Naive Bayes": GaussianNB(var_smoothing=1e-9),
    }

    rows = []
    for name, model in models.items():
        pipeline = make_pipeline(build_preprocessor(), model)
        pipeline.fit(X_train, y_train)

        for split, X, y in [
            ("train", X_train, y_train),
            ("validation", X_val, y_val),
        ]:
            probabilities = pipeline.predict_proba(X)
            predictions = pipeline.classes_[probabilities.argmax(axis=1)]
            metrics = evaluate_predictions(y, predictions, probabilities[:, 1])
            rows.append({"model": name, "split": split, **metrics})

    results = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / "jana_train_validation.csv"
    results.to_csv(path, index=False)

    print(results[["model", "split", "recall", "fp", "fn", "cost"]].to_string(index=False))
    print("Saved:", path)


if __name__ == "__main__":
    main()