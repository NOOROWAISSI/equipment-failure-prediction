
import pandas as pd

from src.config import RESULTS_DIR
from src.data.loader import load_training_data
from src.data.preprocessing import split_training_data
from src.evaluation.metrics import evaluate_predictions
from src.models.final_model import (
    THRESHOLD,
    build_final_model,
    positive_scores,
    predict_at_threshold,
)


def main():
    X_train, X_val, y_train, y_val = split_training_data(
        load_training_data()
    )

    model = build_final_model()
    model.fit(X_train, y_train)

    scores = positive_scores(model, X_val)
    predictions = predict_at_threshold(model, X_val)

    metrics = evaluate_predictions(
        y_val, predictions, scores
    )

    analysis = pd.DataFrame({
        "sample_index": X_val.index,
        "actual": y_val.to_numpy(),
        "predicted": predictions,
        "failure_probability": scores,
        "missing_features": X_val.isna().sum(axis=1).to_numpy(),
    })

    analysis["error_type"] = "Correct"

    analysis.loc[
        (analysis["actual"] == 0)
        & (analysis["predicted"] == 1),
        "error_type"
    ] = "False Positive"

    analysis.loc[
        (analysis["actual"] == 1)
        & (analysis["predicted"] == 0),
        "error_type"
    ] = "False Negative"

    analysis["cost"] = analysis["error_type"].map({
        "Correct": 0,
        "False Positive": 10,
        "False Negative": 500,
    })

    errors = analysis[
        analysis["error_type"] != "Correct"
    ].copy()

    summary = analysis.groupby(
        "error_type"
    ).agg(
        samples=("actual", "size"),
        average_probability=("failure_probability", "mean"),
        average_missing_features=("missing_features", "mean"),
        total_cost=("cost", "sum"),
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    errors.to_csv(
        RESULTS_DIR / "jana_final_errors.csv",
        index=False
    )

    summary.to_csv(
        RESULTS_DIR / "jana_final_error_summary.csv"
    )

    print("Threshold:", THRESHOLD)
    print("\nMetrics:", metrics)

    print("\nError Summary:")
    print(summary.to_string())

    print("\nMissed failures:")
    print(
        errors[
            errors["error_type"] == "False Negative"
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
