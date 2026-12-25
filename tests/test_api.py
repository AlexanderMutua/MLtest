import pytest

from iris_api.app import create_app
from iris_api.train import train

SETOSA = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}
VIRGINICA = {"sepal_length": 6.3, "sepal_width": 3.3, "petal_length": 6.0, "petal_width": 2.5}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    path = tmp_path_factory.mktemp("model") / "model.joblib"
    assert train(path) > 0.85
    return create_app(path).test_client()


def test_health(client):
    assert client.get("/health").get_json() == {"status": "ok"}


@pytest.mark.parametrize("sample,species", [(SETOSA, "setosa"), (VIRGINICA, "virginica")])
def test_predicts_species(client, sample, species):
    response = client.post("/predict", json=sample)
    assert response.status_code == 200
    assert response.get_json()["prediction"] == species


@pytest.mark.parametrize(
    "payload", [None, [], {}, {**SETOSA, "petal_width": "wide"}, {**SETOSA, "petal_width": -1}]
)
def test_rejects_bad_input(client, payload):
    response = client.post("/predict", json=payload)
    assert response.status_code == 400
    assert "error" in response.get_json()
