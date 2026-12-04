
import joblib

from src.config import ARTIFACTS_DIR
from src.data.loader import load_training_data
from src.data.preprocessing import split_training_data
from src.models.final_model import build_final_model


def main():
    X_train, _, y_train, _ = split_training_data(
        load_training_data()
    )

    model = build_final_model()

    print("Training final Random Forest...", flush=True)
    model.fit(X_train, y_train)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    path = ARTIFACTS_DIR / "final_model.joblib"

    joblib.dump(model, path)
    print("Saved:", path)


if __name__ == "__main__":
    main()
