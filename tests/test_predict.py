"""Tests for src/predict.py. A fake model stands in, so no model.pkl is needed."""
import numpy as np
import pytest

from src import predict


class FakeModel:
    def predict(self, df):
        self.seen = df
        return np.array([1])

    def predict_proba(self, df):
        return np.array([[0.2, 0.8]])


@pytest.fixture
def fake_model(monkeypatch):
    model = FakeModel()
    monkeypatch.setattr(predict, "_model", model)
    return model


def test_returns_churn_class_and_probability(fake_model):
    result = predict.predict_one({"age": 40})

    assert result == {"prediction": 1, "probability": 0.8}
    assert type(result["prediction"]) is int
    assert type(result["probability"]) is float


def test_passes_features_as_one_row(fake_model):
    predict.predict_one({"age": 40, "country": "Spain"})

    assert fake_model.seen.to_dict("records") == [{"age": 40, "country": "Spain"}]


def test_model_is_loaded_only_once(monkeypatch):
    calls = []

    def fake_load(path):
        calls.append(path)
        return FakeModel()

    monkeypatch.setattr(predict, "_model", None)
    monkeypatch.setattr(predict.joblib, "load", fake_load)

    predict.get_model()
    predict.get_model()

    assert calls == ["src/model.pkl"]