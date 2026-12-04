
import numpy as np
import pandas as pd

from src.config import RANDOM_STATE, RESULTS_DIR
from src.data.loader import load_training_data
from src.data.preprocessing import split_training_data
from src.evaluation.metrics import evaluate_predictions
from src.models.final_model import (
    build_final_model,
    positive_scores,
    predict_at_threshold,
)


def main():
    X_train, X_val, y_train, y_val = split_training_data(
        load_training_data()
    )

    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)

    model = build_final_model()

    print("Training final Random Forest...", flush=True)
    model.fit(X_train, y_train)

    rows = []
    rng = np.random.default_rng(RANDOM_STATE)

    # Calculate feature statistics from training data only.
    std = X_train.std().replace(0, 1).fillna(1)

    def evaluate(name, level, X):
        scores = positive_scores(model, X)
        predictions = predict_at_threshold(model, X)
        metrics = evaluate_predictions(
            y_val, predictions, scores
        )

        rows.append({
            "experiment": name,
            "level": level,
            **metrics,
        })

        print(
            f"{name} ({level}): "
            f"Recall={metrics['recall']:.4f}, "
            f"FP={metrics['fp']}, "
            f"FN={metrics['fn']}, "
            f"Cost={metrics['cost']}",
            flush=True,
        )

    # Original validation data.
    evaluate("Clean Validation", 0, X_val)

    # Simulate additional missing sensor measurements.
    missing_mask = rng.random(X_val.shape)

    for rate in [0.05, 0.10, 0.20]:
        X_missing = X_val.mask(missing_mask < rate)
        evaluate("Missing Values", rate, X_missing)

    # Simulate noisy sensor measurements.
    noise = rng.normal(0, 1, X_val.shape)

    for level in [0.05, 0.10, 0.20]:
        X_noise = X_val + noise * std.to_numpy() * level
        evaluate("Gaussian Noise", level, X_noise)

    # Simulate systematic changes in feature distributions.
    for level in [0.10, 0.20, 0.30]:
        X_shift = X_val + std * level
        evaluate("Distribution Shift", level, X_shift)

    results = pd.DataFrame(rows)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    path = RESULTS_DIR / "jana_final_robustness.csv"
    results.to_csv(path, index=False)

    print("\nResults:")
    print(results[
        ["experiment", "level", "recall", "fp", "fn", "cost"]
    ].to_string(index=False))

    print("\nSaved:", path)


if __name__ == "__main__":
    main()
