"""Tests for the FastAPI app in app/serve.py."""
import pytest
from fastapi.testclient import TestClient

from app import serve
from src.train import CATEGORICAL, NUMERIC

client = TestClient(serve.app)

CUSTOMER = {
    "credit_score": 650,
    "country": "France",
    "gender": "Female",
    "age": 40,
    "tenure": 3,
    "balance": 60000.0,
    "products_number": 2,
    "credit_card": 1,
    "active_member": 1,
    "estimated_salary": 50000.0,
}


def test_health_check():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_api_fields_match_training_columns():
    assert set(serve.CustomerFeatures.model_fields) == set(NUMERIC + CATEGORICAL)


def test_predict_sends_customer_to_model(monkeypatch):
    received = []

    def fake_predict_one(features):
        received.append(features)
        return {"prediction": 0, "probability": 0.1}

    monkeypatch.setattr(serve, "predict_one", fake_predict_one)

    response = client.post("/predict", json=CUSTOMER)

    assert response.status_code == 200
    assert response.json() == {"prediction": 0, "probability": 0.1}
    assert received == [CUSTOMER]


@pytest.mark.parametrize("field, bad_value", [
    ("credit_score", 200),
    ("country", "Italy"),
    ("age", 17),
    ("tenure", 11),
    ("balance", -1),
    ("products_number", 0),
    ("credit_card", 2),
])
def test_predict_rejects_bad_values(field, bad_value):
    response = client.post("/predict", json={**CUSTOMER, field: bad_value})

    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", field]


def test_predict_rejects_missing_field():
    incomplete = {k: v for k, v in CUSTOMER.items() if k != "age"}

    response = client.post("/predict", json=incomplete)

    assert response.status_code == 422