"""
Global configuration for the Churn Prediction Service.
All constants are defined here to ensure consistency across training and production.
"""
import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

# Reproducibility: Fixed seed ensures identical train/test splits and model initialization
RANDOM_STATE = 42

# Business Logic: Threshold for churn prediction
# Default is 0.5, but will be tuned in Phase 8 based on FN/FP cost analysis
DEFAULT_CHURN_THRESHOLD = 0.5

# Monitoring: Number of requests to keep in the drift sliding window
DRIFT_WINDOW_SIZE = 500

# Security: API Key for authentication (loaded from environment in production)
API_KEY = os.getenv("CHURN_API_KEY", "dev-secret-key-change-in-production")