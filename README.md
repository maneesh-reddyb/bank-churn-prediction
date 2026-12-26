# Customer Churn Prediction — End-to-End ML Pipeline

## Problem Statement
When customers leave a bank, it loses their future revenue and has to spend money replacing them. This project estimates how likely each customer is to leave, using their profile and account activity. A retention team could use the scores to decide whom to contact first, and the explanations to understand why a customer is at risk.

## Dataset
- **Source:** [Bank Customer Churn Dataset (Kaggle)](https://www.kaggle.com/datasets/gauravtopre/bank-customer-churn-dataset)
- **Size:** 10,000 rows, 12 columns, no missing values or duplicates
- **Target variable:** `churn`, binary (1 = left, 0 = stayed)
- **Class balance:** imbalanced, 20.4% churned and 79.6% stayed. Always predicting "stayed" would be 79.6% accurate but find no churners, so accuracy is not used to choose the model.

## Approach
_The code for these steps has not been uploaded to this repository yet._

1. **EDA (in progress):** distributions, correlations and churn rate by group
2. **Preprocessing:** drop `customer_id`, scale numeric columns and one-hot encode country and gender, all inside the model pipeline
3. **Modeling:** Logistic Regression (baseline) → Random Forest → XGBoost
4. **Imbalance handling:** compared each model with and without SMOTE, applied to training folds only. SMOTE did not improve PR-AUC, so the final model tunes its decision threshold (0.315) instead.
5. **Evaluation:** precision, recall, F1, ROC-AUC and PR-AUC, plus SHAP feature importance. Final XGBoost model on the test set: precision 0.628, recall 0.627, ROC-AUC 0.869, PR-AUC 0.715.
6. **Deployment:** FastAPI backend serving predictions and a Streamlit demo, both run locally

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
