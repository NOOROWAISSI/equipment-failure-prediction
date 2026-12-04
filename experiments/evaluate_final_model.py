import argparse
import json
import joblib
from src.config import ARTIFACTS_DIR, RESULTS_DIR
from src.data.loader import load_training_data, load_test_data
from src.data.preprocessing import split_training_data
from src.evaluation.metrics import evaluate_predictions
from src.models.final_model import build_final_model, positive_scores, THRESHOLD


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--final-test", action="store_true",
                        help="Run only after team freezes the model and threshold")
    args = parser.parse_args()
    if not args.final_test:
        parser.error("Final test is reserved. Supply --final-test only after approval.")
    out = RESULTS_DIR / "final_test.json"
    if out.exists():
        parser.error("Final test results already exist; do not repeat model selection on test data.")
    X, V, y, v = split_training_data(load_training_data())
    model = build_final_model().fit(X, y)
    validation_scores = positive_scores(model, V)
    validation = evaluate_predictions(v, validation_scores >= THRESHOLD, validation_scores)
    if validation["cost"] != 6610 or validation["tp"] != 195 or validation["fp"] != 411:
        raise RuntimeError("Frozen validation results did not reproduce. Test data not loaded.")
    test = load_test_data()
    X_test = test.drop(columns="class")
    y_test = test["class"]
    test_scores = positive_scores(model, X_test)
    metrics = evaluate_predictions(y_test, test_scores >= THRESHOLD, test_scores)
    baseline = evaluate_predictions(y_test, y_test * 0, y_test * 0)
    result = {"model": "Random Forest (balanced)", "threshold": THRESHOLD,
              "training_records": len(X), "test_records": len(test),
              "validation": validation, "test": metrics, "majority_baseline": baseline}
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, ARTIFACTS_DIR / "final_model.joblib")
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
