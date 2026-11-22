"""
Data preprocessing module.
Builds a scikit-learn Pipeline to ensure identical transformations 
in both training and production, preventing data leakage.
"""
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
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
        # Replace blank strings with NaN, then convert to numeric
        X["TotalCharges"] = pd.to_numeric(
            X["TotalCharges"].replace(" ", np.nan), errors="coerce"
        )
        return X


def build_preprocessor() -> Pipeline:
    """
    Constructs the preprocessing pipeline.
    - Numerical: Median imputation + Standard Scaling.
    - Categorical: Constant imputation ('missing') + One-Hot Encoding (ignoring unknown categories).
    """
    numeric_features: List[str] = ["tenure", "MonthlyCharges", "TotalCharges"]
    categorical_features: List[str] = [
        "gender",
        "SeniorCitizen",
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
    ]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            # handle_unknown='ignore' is CRITICAL for production: prevents the API
            # from crashing if it receives a new category it hasn't seen before.
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",  # Drop 'customerID' and 'Churn' (target)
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
    The Drift Monitor will compare live data against this baseline.
    """
    numeric_features: List[str] = ["tenure", "MonthlyCharges", "TotalCharges"]
    categorical_features: List[str] = [
        "gender",
        "SeniorCitizen",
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
    ]

    # SENIOR FIX: Add explicit type annotation to satisfy Mypy
    reference: Dict[str, Dict[str, Any]] = {"numeric": {}, "categorical": {}}

    # For numeric: save 10th, 50th (median), and 90th percentiles
    for col in numeric_features:
        if col in df.columns:
            clean_series = pd.to_numeric(
                df[col].replace(" ", np.nan), errors="coerce"
            ).dropna()
            reference["numeric"][col] = {
                "q10": float(clean_series.quantile(0.10)),
                "q50": float(clean_series.quantile(0.50)),
                "q90": float(clean_series.quantile(0.90)),
            }

    # For categorical: save value proportions (probabilities)
    for col in categorical_features:
        if col in df.columns:
            proportions = df[col].value_counts(normalize=True).to_dict()
            reference["categorical"][col] = {
                str(k): float(v) for k, v in proportions.items()
            }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(reference, f, indent=2)