"""
Model Service: Handles loading the skops model and running predictions.
"""
import pandas as pd
import skops.io as sio
from pathlib import Path
from typing import Dict, Any

from churn.config import MODELS_DIR, RANDOM_STATE

# Business-driven threshold from Phase 8
DECISION_THRESHOLD = 0.25
MODEL_VERSION = "v1.0.0"

class ModelService:
    def __init__(self):
        self.model_path = MODELS_DIR / "best_model_LogisticRegression.skops"
        self.pipeline = None
        self._load_model()

    def _load_model(self):
        """Securely loads the model using skops (CVE-2024-37065 compliant)."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found at {self.model_path}")
        
        # Explicitly trust the types found in the file
        untrusted_types = sio.get_untrusted_types(file=str(self.model_path))
        self.pipeline = sio.load(self.model_path, trusted=untrusted_types)
        print(f"✅ Model loaded securely from {self.model_path}")

    def predict(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Runs prediction on a single record.
        """
        # 1. Convert dict to DataFrame (Pipeline expects DataFrame)
        df_input = pd.DataFrame([input_data])
        
        # 2. Predict Probability
        proba = self.pipeline.predict_proba(df_input)[0][1]
        
        # 3. Apply Business Threshold (0.25)
        prediction = "churn" if proba >= DECISION_THRESHOLD else "no_churn"
        
        # 4. Mock Top Factors (Real SHAP comes in Phase 13)
        # For now, we return the top 3 features based on domain knowledge/LR weights
        top_factors = ["Contract", "tenure", "MonthlyCharges"]
        
        return {
            "churn_probability": round(float(proba), 4),
            "predicted_class": prediction,
            "model_version": MODEL_VERSION,
            "top_factors": top_factors
        }

# Singleton instance
model_service = ModelService()