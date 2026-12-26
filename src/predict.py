"""Shared inference helper used by both the FastAPI app and local testing."""
import joblib
import pandas as pd

MODEL_PATH = "src/model.pkl"
_model = None


def get_model():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model


def predict_one(features: dict) -> dict:
    model = get_model()
    df = pd.DataFrame([features])
    pred = model.predict(df)[0]
    prob = model.predict_proba(df)[0, 1]
    return {"prediction": int(pred), "probability": float(prob)}
