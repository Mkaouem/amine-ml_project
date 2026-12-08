"""API tests with FastAPI's TestClient (run with: python -m pytest tests)."""

import os

import pytest

pytestmark = pytest.mark.skipif(
    not (os.path.exists("model.joblib") and os.path.exists("preprocessor.joblib")),
    reason="Train the model first: python pipeline_prefect.py --flow train",
)


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    import app as api_module

    return TestClient(api_module.app), api_module.preprocessor["example"]


def test_health(client):
    test_client, _ = client
    response = test_client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_predict_valid_student(client):
    test_client, example = client
    response = test_client.post("/predict", json=example)
    assert response.status_code == 200
    assert response.json()["prediction"] in (0, 1)


def test_missing_feature_returns_422(client):
    test_client, example = client
    incomplete = {k: v for k, v in example.items() if k != "age"}
    assert test_client.post("/predict", json=incomplete).status_code == 422


def test_text_instead_of_number_returns_422(client):
    test_client, example = client
    assert (
        test_client.post("/predict", json={**example, "age": "abc"}).status_code == 422
    )


def test_unknown_category_returns_400(client):
    test_client, example = client
    response = test_client.post("/predict", json={**example, "gender": "Martian"})
    assert response.status_code == 400
