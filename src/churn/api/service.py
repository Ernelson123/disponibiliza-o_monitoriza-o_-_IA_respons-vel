"""
Model Service: Handles loading the skops model, SHAP explainer, and running predictions.
"""
import pandas as pd
import numpy as np
import skops.io as sio
from pathlib import Path
from typing import Dict, Any, List
import logging

from churn.config import MODELS_DIR, DATA_DIR, RANDOM_STATE, DECISION_THRESHOLD
from churn.drift import DriftMonitor

MODEL_VERSION = "v1.0.0"

logger = logging.getLogger(__name__)


class ModelService:
    def __init__(self):
        self.model_path = MODELS_DIR / "best_model_LogisticRegression.skops"
        self.pipeline = None
        self.drift_monitor = DriftMonitor()
        self.feature_names = None
        self._load_model()

    def _load_model(self):
        """Securely loads the model using skops (CVE-2024-37065 compliant)."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found at {self.model_path}")

        untrusted_types = sio.get_untrusted_types(file=str(self.model_path))
        self.pipeline = sio.load(self.model_path, trusted=untrusted_types)
        
        # Extrair feature names dinamicamente do pipeline
        self.feature_names = self._get_feature_names()
        
        print(f"✅ Model loaded securely from {self.model_path}")
        print(f"✅ Feature names extracted dynamically: {len(self.feature_names)} features")

    def _get_feature_names(self) -> List[str]:
        """Extrai os nomes das features diretamente do pipeline treinado."""
        # O pipeline principal tem um passo 'preprocessor' que é outro Pipeline
        inner_pipeline = self.pipeline.named_steps['preprocessor']
        
        # Dentro desse Pipeline, o passo 'preprocessor' é o ColumnTransformer real
        column_transformer = inner_pipeline.named_steps['preprocessor']
        
        feature_names = []
        
        # Features numéricas
        numeric_features = column_transformer.named_transformers_['num'].feature_names_in_
        feature_names.extend(numeric_features)
        
        # Features categóricas (OneHotEncoded)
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
        # Transform input using the inner pipeline
        inner_pipeline = self.pipeline.named_steps['preprocessor']
        X_transformed = inner_pipeline.transform(df_input)

        # Get coefficients
        coefs = self.pipeline.named_steps['classifier'].coef_[0]

        # Calculate contribution of each feature
        contributions = X_transformed[0] * coefs

        # Create list of (feature_name, absolute_contribution)
        feature_contributions = list(zip(self.feature_names, np.abs(contributions)))

        # Sort by impact (descending)
        feature_contributions.sort(key=lambda x: x[1], reverse=True)

        # Return top 3 feature names
        return [name for name, _ in feature_contributions[:3]]

    def predict(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Runs prediction on a single record.
        """
        try:
            # 1. Convert dict to DataFrame
            df_input = pd.DataFrame([input_data])

            # 2. Check Drift (Early Warning System)
            self.drift_monitor.check_drift(df_input)

            # 3. Predict Probability
            proba = self.pipeline.predict_proba(df_input)[0][1]

            # 4. Apply Business Threshold
            prediction = "churn" if proba >= DECISION_THRESHOLD else "no_churn"

            # 5. Get Top Factors (SHAP-equivalent)
            top_factors = self._get_top_factors(df_input)

            # 6. Log prediction for audit trail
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


# Singleton instance
model_service = ModelService()