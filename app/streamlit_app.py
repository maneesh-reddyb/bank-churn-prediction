"""Demo UI. Run: streamlit run app/streamlit_app.py

If API_URL is set, predictions come from the FastAPI service.
Otherwise the model is loaded directly, which is how the online demo runs.
"""
import os
import sys
from pathlib import Path

import requests
import streamlit as st

# Make the repo root importable so "src" can be found
sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.predict import predict_one

API_URL = os.environ.get("API_URL")

st.set_page_config(page_title="Bank Churn Demo", page_icon="📊")
st.title("Bank Customer Churn Prediction")

payload = {
    "credit_score": st.number_input("Credit score", 300, 850, 650),
    "country": st.selectbox("Country", ["France", "Germany", "Spain"]),
    "gender": st.selectbox("Gender", ["Female", "Male"]),
    "age": st.number_input("Age", 18, 100, 40),
    "tenure": st.number_input("Tenure (years)", 0, 10, 5),
    "balance": st.number_input("Balance", min_value=0.0, value=75000.0),
    "products_number": st.number_input("Number of products", 1, 4, 1),
    "credit_card": int(st.checkbox("Has a credit card", value=True)),
    "active_member": int(st.checkbox("Active member", value=True)),
    "estimated_salary": st.number_input("Estimated salary", min_value=0.0, value=100000.0),
}

if st.button("Predict"):
    try:
        if API_URL:
            response = requests.post(API_URL, json=payload, timeout=10)
            response.raise_for_status()
            result = response.json()
        else:
            result = predict_one(payload)
        st.metric("Churn probability", f"{result['probability']:.1%}")
        st.write("Prediction:", "Will churn" if result["prediction"] == 1 else "Will stay")
    except requests.RequestException as e:
        st.error(f"API request failed: {e}")
