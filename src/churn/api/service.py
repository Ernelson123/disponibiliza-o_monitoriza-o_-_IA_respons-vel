"""
Model Service: Handles loading the skops model, SHAP explainer, and running predictions.
SECURITY: Uses explicit type allowlist for skops (CVE-2024-37065 compliant).
"""
import pandas as pd
import numpy as np
import skops.io as sio
from pathlib import Path
from typing import Dict, Any, List
import logging

from churn.config import MODELS_DIR, DATA_DIR, RANDOM_STATE, DECISION_THRESHOLD
from churn.drift import DriftMonitor
from churn.preprocessing import TRAINING_FEATURES

MODEL_VERSION = "v1.0.0"

logger = logging.getLogger(__name__)


class ModelSecurityError(Exception):
    """Raised when a model file contains unauthorized types (possible tampering)."""
    pass


# Lista explícita de tipos permitidos (revista manualmente)
ALLOWED_SKOPS_TYPES = [
    # scikit-learn
    "sklearn.linear_model._logistic.LogisticRegression",
    "sklearn.preprocessing._data.StandardScaler",
    "sklearn.impute._base.SimpleImputer",
    "sklearn.preprocessing._encoders.OneHotEncoder",
    "sklearn.compose._column_transformer.ColumnTransformer",
    "sklearn.pipeline.Pipeline",
    "sklearn.base.BaseEstimator",
    "sklearn.base.TransformerMixin",
    
    # numpy
    "numpy.ndarray",
    "numpy.dtype",
    "numpy.float64",
    "numpy.float32",
    "numpy.int64",
    "numpy.int32",
    
    # Custom transformers (do nosso projeto)
    "churn.preprocessing.TotalChargesConverter",
    
    # Python builtins
    "builtins.dict",
    "builtins.list",
    "builtins.str",
    "builtins.int",
    "builtins.float",
    "builtins.bool",
    "builtins.NoneType",
]


class ModelService:
    def __init__(self):
        self.model_path = MODELS_DIR / "best_model_LogisticRegression.skops"
        self.pipeline = None
        self.drift_monitor = DriftMonitor()
        self.feature_names = None
        self._load_model()

    def _load_model(self):
        """Securely loads the model using skops with explicit type allowlist."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found at {self.model_path}")

        # Get types from model file
        untrusted_types = sio.get_untrusted_types(file=str(self.model_path))
        
        # Validate: reject if any type is not in allowlist
        unauthorized = set(untrusted_types) - set(ALLOWED_SKOPS_TYPES)
        if unauthorized:
            raise ModelSecurityError(
                f"Model contains unauthorized types: {unauthorized}. "
                "Possible model tampering detected."
            )
        
        # Load with explicit allowlist (NOT untrusted_types)
        self.pipeline = sio.load(self.model_path, trusted=ALLOWED_SKOPS_TYPES)
        self.feature_names = self._get_feature_names()
        
        print(f"✅ Model loaded securely with explicit type allowlist")
        print(f"✅ Feature names extracted dynamically: {len(self.feature_names)} features")

    def _get_feature_names(self) -> List[str]:
        """Extrai os nomes das features diretamente do pipeline treinado."""
        inner_pipeline = self.pipeline.named_steps['preprocessor']
        column_transformer = inner_pipeline.named_steps['preprocessor']
        
        feature_names = []
        
        numeric_features = column_transformer.named_transformers_['num'].feature_names_in_
        feature_names.extend(numeric_features)
        
        categorical_features = column_transformer.named_transformers_['cat'].feature_names_in_
        ohe = column_transformer.named_transformers_['cat'].named_steps['onehot']
        
        for feature, categories in zip(categorical_features, ohe.categories_):
            for category in categories:
                feature_names.append(f"{feature}_{category}")
        
        return feature_names

    def _get_top_factors(self, df_input: pd.DataFrame) -> List[str]:
        """
        Calculates top 3 factors using Linear SHAP logic (Coefficient * Feature Value).
        """
        inner_pipeline = self.pipeline.named_steps['preprocessor']
        X_transformed = inner_pipeline.transform(df_input)

        coefs = self.pipeline.named_steps['classifier'].coef_[0]
        contributions = X_transformed[0] * coefs

        feature_contributions = list(zip(self.feature_names, np.abs(contributions)))
        feature_contributions.sort(key=lambda x: x[1], reverse=True)

        return [name for name, _ in feature_contributions[:3]]

    def predict(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Runs prediction on a single record.
        """
        try:
            df_input = pd.DataFrame([input_data])
            self.drift_monitor.check_drift(df_input)

            proba = self.pipeline.predict_proba(df_input)[0][1]
            prediction = "churn" if proba >= DECISION_THRESHOLD else "no_churn"
            top_factors = self._get_top_factors(df_input)

            logger.info(
                f"Prediction | tenure={input_data.get('tenure')} | "
                f"prob={proba:.4f} | class={prediction} | "
                f"top_factors={top_factors}"
            )

            return {
                "churn_probability": round(float(proba), 4),
                "predicted_class": prediction,
                "model_version": MODEL_VERSION,
                "top_factors": top_factors
            }
        except Exception as e:
            logger.error(f"Prediction failed: {str(e)}")
            raise


model_service = ModelService()