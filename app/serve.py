from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.predict import predict_one

app = FastAPI(title="Bank Churn Prediction API")


class CustomerFeatures(BaseModel):
    credit_score: int = Field(ge=300, le=850)
    country: Literal["France", "Germany", "Spain"]
    gender: Literal["Female", "Male"]
    age: int = Field(ge=18, le=100)
    tenure: int = Field(ge=0, le=10)
    balance: float = Field(ge=0)
    products_number: int = Field(ge=1, le=4)
    credit_card: Literal[0, 1]
    active_member: Literal[0, 1]
    estimated_salary: float = Field(ge=0)


@app.get("/")
def root():
    return {"status": "ok"}


@app.post("/predict")
def predict(features: CustomerFeatures):
    return predict_one(features.model_dump())