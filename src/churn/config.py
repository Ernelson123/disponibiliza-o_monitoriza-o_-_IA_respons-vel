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

# Business Logic: Centralized Threshold (Tuned in Phase 8)
# Reads from environment variable (for production tuning) or defaults to the optimized 0.25
DECISION_THRESHOLD = float(os.getenv("DECISION_THRESHOLD", 0.46))

# Monitoring: Number of requests to keep in the drift sliding window
DRIFT_WINDOW_SIZE = 500

# Security: API Key for authentication
# In production, this MUST be set via environment variables. 
# We do NOT use a hardcoded fallback secret for security reasons.
API_KEY = os.getenv("CHURN_API_KEY")

# Monitoring: fraction of the window outside training q10-q90 that triggers an alert.
# Normal data sits around 0.2 by construction; 0.5 avoids per-client false positives.
PSI_ALERT_THRESHOLD = float(os.getenv("PSI_ALERT_THRESHOLD", 0.5))