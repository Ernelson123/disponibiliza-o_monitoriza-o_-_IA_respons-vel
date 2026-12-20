"""
Prometheus metrics definitions for the Churn Prediction API.
"""
from prometheus_client import Gauge, Counter, Histogram

# Counter for total prediction requests, labeled by status (success/error)
PREDICTION_REQUESTS = Counter(
    'churn_predictions_total',
    'Total number of prediction requests',
    ['status']
)

# Histogram for prediction latency in seconds
PREDICTION_LATENCY = Histogram(
    'churn_prediction_latency_seconds',
    'Time taken for prediction'
)

# Métricas de Drift (Fase 12)
DRIFT_PSI_GAUGE = Gauge(
    'churn_drift_psi',
    'Population Stability Index per feature',
    ['feature']
)

DRIFT_ALERTS = Counter(
    'churn_drift_alerts_total',
    'Total number of drift alerts triggered (PSI > 0.2)'
)