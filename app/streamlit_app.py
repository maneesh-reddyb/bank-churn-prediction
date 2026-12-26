"""Demo UI. Run: streamlit run app/streamlit_app.py"""
import requests
import streamlit as st

API_URL = "http://localhost:8000/predict"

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
        response = requests.post(API_URL, json=payload, timeout=10)
        response.raise_for_status()
        result = response.json()
        st.metric("Churn probability", f"{result['probability']:.1%}")
        st.write("Prediction:", "Will churn" if result["prediction"] == 1 else "Will stay")
    except requests.RequestException as e:
        st.error(f"API request failed: {e}")