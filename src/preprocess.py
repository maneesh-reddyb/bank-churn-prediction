"""
Reusable preprocessing pipeline.

Keep this separate from your notebook so the exact same transformations run
at training time and at inference time (via app/serve.py). This is the #1
thing that breaks in rushed ML projects -- train/serve skew.
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

RAW_DATA_PATH = "data/raw.csv"
PROCESSED_DIR = "data/"
TARGET_COL = "Churn"  # TODO: rename to your actual target column


def load_data(path: str = RAW_DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def basic_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    """Drop obvious junk, fix dtypes, handle missing values explicitly."""
    df = df.drop_duplicates()
    # TODO: fill/drop missing values with a documented rationale, e.g.:
    # df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    # df = df.dropna(subset=['TotalCharges'])
    return df


def build_preprocessing_pipeline(numeric_cols, categorical_cols) -> ColumnTransformer:
    """Returns a fitted-later ColumnTransformer. Fit this ONCE on train data,
    save it with joblib, and reuse it at inference time -- never refit on
    test/production data."""
    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown="ignore")

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )
    return preprocessor


def split_and_save(df: pd.DataFrame, target_col: str = TARGET_COL, test_size: float = 0.2):
    X = df.drop(columns=[target_col])
    y = df[target_col]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    X_train.to_csv(f"{PROCESSED_DIR}/X_train.csv", index=False)
    X_test.to_csv(f"{PROCESSED_DIR}/X_test.csv", index=False)
    y_train.to_csv(f"{PROCESSED_DIR}/y_train.csv", index=False)
    y_test.to_csv(f"{PROCESSED_DIR}/y_test.csv", index=False)
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    df = load_data()
    df = basic_cleaning(df)
    split_and_save(df)
    print("Preprocessing complete. Train/test splits saved to data/.")
