# Customer Churn Prediction: End-to-End ML Pipeline

## Problem Statement
When customers leave a bank, it loses their future revenue and has to spend money replacing them. This project estimates how likely each customer is to leave, using their profile and account activity. A retention team could use the scores to decide whom to contact first, and the explanations to understand why a customer is at risk.

## Dataset
- **Source:** [Bank Customer Churn Dataset (Kaggle)](https://www.kaggle.com/datasets/gauravtopre/bank-customer-churn-dataset)
- **Size:** 10,000 rows, 12 columns, no missing values or duplicates
- **Target variable:** `churn`, binary (1 = left, 0 = stayed)
- **Class balance:** imbalanced, 20.4% churned and 79.6% stayed. Always predicting "stayed" would be 79.6% accurate but find no churners, so accuracy is not used to choose the model.

## Approach
1. **EDA:** distributions, correlations and churn rate by group
2. **Preprocessing:** drop `customer_id`, scale numeric columns and one-hot encode country and gender, all inside the model pipeline
3. **Modeling:** Logistic Regression (baseline) → Random Forest → XGBoost
4. **Imbalance handling:** compared each model with and without SMOTE, applied to training folds only. SMOTE did not improve PR-AUC, so the final model tunes its decision threshold (0.335) instead.
5. **Evaluation:** precision, recall, F1, ROC-AUC and PR-AUC, plus SHAP feature importance
6. **Deployment:** FastAPI backend serving predictions and a Streamlit demo that is live online

## Results
Cross-validation scores on the training data, without SMOTE and before threshold tuning:

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.597 | 0.214 | 0.315 | 0.763 | 0.469 |
| Random Forest | 0.786 | 0.446 | 0.569 | 0.859 | 0.684 |
| **XGBoost** | 0.784 | 0.445 | 0.568 | 0.863 | **0.696** |

I chose XGBoost because it had the highest PR-AUC, which suits imbalanced data.

Final XGBoost model on 2,000 unseen customers, using the tuned threshold:

| Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| 0.648 | 0.607 | 0.627 | 0.868 | 0.715 |

The model finds about 61% of the customers who leave, and about 65% of those it flags really do leave. Number of products, age and account activity influence its predictions most.

![SHAP feature importance](reports/shap_summary.png)

## Demo: [try it live](https://bank-churn-prediction-apphy6ptangvryqujrmj5sy.streamlit.app)
![Streamlit churn prediction demo](reports/demo.png)

## Architecture
```
data/raw.csv → train.py → model.pkl → FastAPI (serve.py) → Streamlit UI
```

## How to Run Locally
1. Download the dataset from Kaggle and save it as `data/raw.csv`.
2. Install the libraries and train the model:
```bash
pip install -r requirements.txt
python src/train.py
```
3. Start the API:
```bash
uvicorn app.serve:app --reload
```
4. In a second terminal, start the demo:
```bash
streamlit run app/streamlit_app.py
```

## Project Structure
```
├── app/
│   ├── serve.py           # FastAPI app
│   └── streamlit_app.py   # demo frontend
├── reports/               # SHAP chart and demo screenshot
├── src/
│   ├── train.py           # model comparison, training and evaluation
│   └── predict.py         # inference helper used by the API
├── tests/
├── Dockerfile
└── requirements.txt
```

## Limitations and Next Steps
- The data is a single snapshot with no dates, so the model cannot show when a customer will leave.
- SHAP shows what influences the model's predictions, not what causes customers to leave.
- Next: retrain on newer data and choose the threshold based on retention costs.