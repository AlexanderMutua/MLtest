"""Flask application that serves Iris predictions."""
import math

import joblib
from flask import Flask, jsonify, request

from iris_api.train import MODEL_PATH

SPECIES = ("setosa", "versicolor", "virginica")
FEATURES = ("sepal_length", "sepal_width", "petal_length", "petal_width")


def parse_features(payload):
    """Return four finite, positive measurements in cm, or raise ValueError."""
    if not isinstance(payload, dict):
        raise ValueError("Send a JSON object.")
    values = []
    for name in FEATURES:
        value = payload.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"'{name}' must be a number.")
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"'{name}' must be a positive number.")
        values.append(float(value))
    return values


def create_app(model_path=MODEL_PATH):
    app = Flask(__name__)
    model = joblib.load(model_path)

    @app.get("/health")
    def health():
        return jsonify(status="ok")

    @app.post("/predict")
    def predict():
        try:
            features = parse_features(request.get_json(silent=True))
        except ValueError as error:
            return jsonify(error=str(error)), 400
        probabilities = model.predict_proba([features])[0]
        return jsonify(
            prediction=SPECIES[int(probabilities.argmax())],
            probabilities={s: round(float(p), 4) for s, p in zip(SPECIES, probabilities)},
        )

    return app
