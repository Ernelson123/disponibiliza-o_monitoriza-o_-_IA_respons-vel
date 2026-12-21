"""
Data preprocessing module.
Builds a scikit-learn Pipeline to ensure identical transformations 
in both training and production, preventing data leakage.

FAIRNESS NOTE: gender and SeniorCitizen are EXCLUDED from training
to avoid direct discrimination. They are kept in the dataset for
post-hoc fairness auditing only.
"""
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class TotalChargesConverter(BaseEstimator, TransformerMixin):
    """
    Custom transformer to handle the 'TotalCharges' column.
    In the raw dataset, this is a string with blank spaces (" ") for new customers.
    We convert blanks to NaN, then to numeric.
    """

    def fit(self, X: pd.DataFrame, y: Any = None) -> "TotalChargesConverter":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X["TotalCharges"] = pd.to_numeric(
            X["TotalCharges"].replace(" ", np.nan), errors="coerce"
        )
        return X


# FAIRNESS: Features used for training (gender and SeniorCitizen excluded)
TRAINING_FEATURES = {
    "numeric": ["tenure", "MonthlyCharges", "TotalCharges"],
    "categorical": [
        "Partner",
        "Dependents",
        "PhoneService",
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "Contract",
        "PaperlessBilling",
        "PaymentMethod",
    ],
}

# Features kept for auditing only (NOT used in training)
AUDIT_FEATURES = ["gender", "SeniorCitizen"]


def build_preprocessor() -> Pipeline:
    """
    Constructs the preprocessing pipeline.
    - Numerical: Median imputation + Standard Scaling.
    - Categorical: Constant imputation ('missing') + One-Hot Encoding (ignoring unknown categories).
    - FAIRNESS: gender and SeniorCitizen are excluded from training.
    """
    numeric_features = TRAINING_FEATURES["numeric"]
    categorical_features = TRAINING_FEATURES["categorical"]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",  # Drops customerID, Churn, AND audit features (gender, SeniorCitizen)
    )

    return Pipeline(
        steps=[
            ("charge_converter", TotalChargesConverter()),
            ("preprocessor", preprocessor),
        ]
    )


def create_drift_reference(df: pd.DataFrame, output_path: Path) -> None:
    """
    Calculates and saves the statistical reference of the training data.
    Only uses TRAINING features (excludes audit features).
    """
    reference: Dict[str, Dict[str, Any]] = {"numeric": {}, "categorical": {}}

    for col in TRAINING_FEATURES["numeric"]:
        if col in df.columns:
            clean_series = pd.to_numeric(
                df[col].replace(" ", np.nan), errors="coerce"
            ).dropna()
            reference["numeric"][col] = {
                "q10": float(clean_series.quantile(0.10)),
                "q50": float(clean_series.quantile(0.50)),
                "q90": float(clean_series.quantile(0.90)),
            }

    for col in TRAINING_FEATURES["categorical"]:
        if col in df.columns:
            proportions = df[col].value_counts(normalize=True).to_dict()
            reference["categorical"][col] = {
                str(k): float(v) for k, v in proportions.items()
            }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(reference, f, indent=2)