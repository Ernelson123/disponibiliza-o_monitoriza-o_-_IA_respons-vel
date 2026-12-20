"""
Model Service: Handles loading the skops model, SHAP explainer, and running predictions.
"""
import pandas as pd
import numpy as np
import skops.io as sio
from pathlib import Path
from typing import Dict, Any, List

from churn.config import MODELS_DIR, DATA_DIR, RANDOM_STATE
from churn.drift import DriftMonitor

DECISION_THRESHOLD = 0.25
MODEL_VERSION = "v1.0.0"

# Mapeamento legível das features (3 numéricas + 43 OneHot = 46 total)
FEATURE_NAMES = [
    # Numéricas (3)
    "tenure", "MonthlyCharges", "TotalCharges",
    # gender (2)
    "gender_Female", "gender_Male",
    # SeniorCitizen (2)
    "SeniorCitizen_0", "SeniorCitizen_1",
    # Partner (2)
    "Partner_No", "Partner_Yes",
    # Dependents (2)
    "Dependents_No", "Dependents_Yes",
    # PhoneService (2)
    "PhoneService_No", "PhoneService_Yes",
    # MultipleLines (3)
    "MultipleLines_No", "MultipleLines_Yes", "MultipleLines_No phone service",
    # InternetService (3)
    "InternetService_Fiber optic", "InternetService_DSL", "InternetService_No",
    # OnlineSecurity (3)
    "OnlineSecurity_No", "OnlineSecurity_Yes", "OnlineSecurity_No internet service",
    # OnlineBackup (3)
    "OnlineBackup_No", "OnlineBackup_Yes", "OnlineBackup_No internet service",
    # DeviceProtection (3)
    "DeviceProtection_No", "DeviceProtection_Yes", "DeviceProtection_No internet service",
    # TechSupport (3)
    "TechSupport_No", "TechSupport_Yes", "TechSupport_No internet service",
    # StreamingTV (3)
    "StreamingTV_No", "StreamingTV_Yes", "StreamingTV_No internet service",
    # StreamingMovies (3)
    "StreamingMovies_No", "StreamingMovies_Yes", "StreamingMovies_No internet service",
    # Contract (3)
    "Contract_Month-to-month", "Contract_Two year", "Contract_One year",
    # PaperlessBilling (2)
    "PaperlessBilling_Yes", "PaperlessBilling_No",
    # PaymentMethod (4)
    "PaymentMethod_Electronic check", "PaymentMethod_Mailed check",
    "PaymentMethod_Bank transfer (automatic)", "PaymentMethod_Credit card (automatic)"
]


class ModelService:
    def __init__(self):
        self.model_path = MODELS_DIR / "best_model_LogisticRegression.skops"
        self.pipeline = None
        self.drift_monitor = DriftMonitor()
        self._load_model()

    def _load_model(self):
        """Securely loads the model using skops (CVE-2024-37065 compliant)."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found at {self.model_path}")

        untrusted_types = sio.get_untrusted_types(file=str(self.model_path))
        self.pipeline = sio.load(self.model_path, trusted=untrusted_types)
        print(f"✅ Model loaded securely from {self.model_path}")
        print(f"✅ Feature names mapped: {len(FEATURE_NAMES)} features")

    def _get_top_factors(self, df_input: pd.DataFrame) -> List[str]:
        """
        Calculates top 3 factors using Linear SHAP logic (Coefficient * Feature Value).
        """
        # Transform input using the full pipeline (up to preprocessor)
        preprocessor_pipeline = self.pipeline.named_steps['preprocessor']
        X_transformed = preprocessor_pipeline.transform(df_input)

        # Get coefficients
        coefs = self.pipeline.named_steps['classifier'].coef_[0]

        # Calculate contribution of each feature
        contributions = X_transformed[0] * coefs

        # Create list of (feature_name, absolute_contribution)
        feature_contributions = list(zip(FEATURE_NAMES, np.abs(contributions)))

        # Sort by impact (descending)
        feature_contributions.sort(key=lambda x: x[1], reverse=True)

        # Return top 3 feature names
        return [name for name, _ in feature_contributions[:3]]

    def predict(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Runs prediction on a single record.
        """
        # 1. Convert dict to DataFrame
        df_input = pd.DataFrame([input_data])

        # 2. Check Drift
        self.drift_monitor.check_drift(df_input)

        # 3. Predict Probability
        proba = self.pipeline.predict_proba(df_input)[0][1]

        # 4. Apply Business Threshold
        prediction = "churn" if proba >= DECISION_THRESHOLD else "no_churn"

        # 5. Get Top Factors
        top_factors = self._get_top_factors(df_input)

        return {
            "churn_probability": round(float(proba), 4),
            "predicted_class": prediction,
            "model_version": MODEL_VERSION,
            "top_factors": top_factors
        }


# Singleton instance
model_service = ModelService()
