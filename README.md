# Customer Churn Prediction — End-to-End ML Pipeline

## Problem Statement
[Replace with 2-3 sentences: what business problem does this solve, why does churn/fraud
prediction matter, who would use this model and how]

## Dataset
- Source: [e.g. Kaggle Telco Customer Churn / Credit Card Fraud Detection]
- Size: [rows, columns]
- Target variable: [e.g. `Churn` — binary]
- Class balance: [note if imbalanced — this drives your modeling choices below]

## Approach
1. **EDA** — distributions, correlations, missing values (`notebooks/01_eda.ipynb`)
2. **Preprocessing** — cleaning, encoding, feature engineering (`src/preprocess.py`)
3. **Modeling** — Logistic Regression (baseline) → Random Forest → XGBoost (`src/train.py`)
4. **Imbalance handling** — [SMOTE / class_weight — state which and why]
5. **Evaluation** — precision, recall, F1, ROC-AUC (not just accuracy) + SHAP feature importance
6. **Deployment** — FastAPI backend serving predictions + Streamlit UI for demo

## Results
| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | | | | |
| Random Forest | | | | |
| XGBoost | | | | |

[Add 1-2 sentences interpreting these numbers — which model you chose and why, not just
the highest accuracy]

## Live Demo
[Link once deployed on Render / Hugging Face Spaces]

## Architecture
```
Raw data → preprocess.py → train.py → model.pkl → FastAPI (serve.py) → Streamlit UI
                                                         ↓
                                                  Docker container
                                                         ↓
                                                  CI (GitHub Actions)
```

## How to Run Locally
```bash
pip install -r requirements.txt
python src/preprocess.py
python src/train.py
uvicorn app.serve:app --reload       # API on localhost:8000
streamlit run app/streamlit_app.py   # UI on localhost:8501
```

## Project Structure
```
├── data/                  # raw + processed data (gitignored if large)
├── notebooks/             # EDA and experimentation
├── src/
│   ├── preprocess.py      # reusable cleaning + feature engineering
│   ├── train.py           # model training + evaluation
│   └── predict.py         # inference helper used by the API
├── app/
│   ├── serve.py           # FastAPI app
│   └── streamlit_app.py   # demo frontend
├── tests/                 # unit tests (pytest)
├── Dockerfile
└── .github/workflows/ci.yml
```

## Next Steps / Limitations
[Be honest here — e.g. "trained on a static snapshot, would need retraining pipeline for
production drift" — this shows maturity to reviewers]
