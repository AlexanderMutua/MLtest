"""Train the Iris classifier, report held-out accuracy and save the model."""
from pathlib import Path

import joblib
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "iris_model.joblib"


def train(path=MODEL_PATH, seed=42):
    """Fit on 80% of the data, save the model and return accuracy on the other 20%."""
    X, y = load_iris(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(X_train, y_train)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return model.score(X_test, y_test)


if __name__ == "__main__":
    print(f"Held-out accuracy: {train():.3f}")
