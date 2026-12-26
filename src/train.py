"""Compare models by cross-validation, tune the threshold, evaluate once on the test set."""
import os

import joblib
import matplotlib
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report, roc_auc_score
from sklearn.model_selection import (StratifiedKFold, TunedThresholdClassifierCV,
                                     cross_validate, train_test_split)
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NUMERIC = ["credit_score", "age", "tenure", "balance", "products_number",
           "credit_card", "active_member", "estimated_salary"]
CATEGORICAL = ["country", "gender"]
METRICS = ["precision", "recall", "f1", "roc_auc", "average_precision"]


def main():
    df = pd.read_csv("data/raw.csv")
    X, y = df[NUMERIC + CATEGORICAL], df["churn"]  # customer_id is left out
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    prep = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), CATEGORICAL),
    ])
    models = {
        "logreg": LogisticRegression(max_iter=1000),
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, random_state=42),
        "xgboost": XGBClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.03, random_state=42),
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=42)

    rows, pipes = {}, {}
    for name, model in models.items():
        for label, sampler in [("", "passthrough"), ("+smote", SMOTE(random_state=42))]:
            key = name + label
            pipes[key] = Pipeline([("prep", prep), ("smote", sampler), ("model", model)])
            res = cross_validate(pipes[key], X_train, y_train, cv=cv, scoring=METRICS)
            rows[key] = {m: res[f"test_{m}"].mean() for m in METRICS}
    table = pd.DataFrame(rows).T
    print(table.round(3).to_string())

    best = table["average_precision"].idxmax()
    final = TunedThresholdClassifierCV(pipes[best], scoring="f1", cv=cv).fit(X_train, y_train)
    probs = final.predict_proba(X_test)[:, 1]
    print(f"\nBest: {best}, threshold {final.best_threshold_:.3f}")
    print(f"Test ROC-AUC {roc_auc_score(y_test, probs):.3f}, "
          f"PR-AUC {average_precision_score(y_test, probs):.3f}")
    print(classification_report(y_test, final.predict(X_test), digits=3))
    joblib.dump(final, "src/model.pkl")

    # SHAP: which features drive the predictions
    fitted = final.estimator_
    names = [n.split("__")[1] for n in fitted["prep"].get_feature_names_out()]
    background = fitted["prep"].transform(X_train.sample(100, random_state=42))
    explainer = shap.Explainer(fitted["model"], background, feature_names=names)
    values = explainer(fitted["prep"].transform(X_test.sample(500, random_state=42)))
    if values.values.ndim == 3:  # random forest returns one set per class
        values = values[:, :, 1]
    shap.plots.beeswarm(values, show=False)
    os.makedirs("reports", exist_ok=True)
    plt.savefig("reports/shap_summary.png", bbox_inches="tight", dpi=150)


if __name__ == "__main__":
    main()