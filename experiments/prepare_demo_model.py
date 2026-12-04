import joblib
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline

from src.config import ARTIFACTS_DIR
from src.data.loader import load_training_data
from src.data.preprocessing import build_preprocessor, split_training_data


def main():
    X_train, _, y_train, _ = split_training_data(load_training_data())
    model = make_pipeline(build_preprocessor(), GaussianNB(var_smoothing=1e-9))
    model.fit(X_train, y_train)

    ARTIFACTS_DIR.mkdir(exist_ok=True)
    path = ARTIFACTS_DIR / "gaussian_nb_demo.joblib"
    joblib.dump(model, path)
    print("Saved:", path)


if __name__ == "__main__":
    main()