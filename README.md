# Iris classification API

A small Flask service that predicts the species of an Iris flower from four measurements. It shows a complete path from training to a tested, containerised API.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m iris_api.train         # trains and saves the model
flask --app iris_api.app run
```

Or with Docker:

```bash
docker build -t iris-api .
docker run -p 8000:8000 iris-api
```

The local server uses port 5000 and Docker uses port 8000.

## Use it

```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}'
```

```json
{"prediction": "setosa", "probabilities": {"setosa": 0.9808, "versicolor": 0.0192, "virginica": 0.0}}
```

Measurements are in centimetres. Invalid input returns status 400 with an explanation. `GET /health` reports whether the service is up.

## Method

Standardised features and logistic regression, trained on scikit-learn's Iris dataset with a stratified 80/20 split (seed 42). Accuracy on the 30 held-out flowers is 0.933. With a test set this small, treat that as a rough estimate.

## Test it

```bash
pytest
```
