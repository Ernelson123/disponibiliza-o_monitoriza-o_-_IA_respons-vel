"""
Prometheus metrics definitions for the Churn Prediction API.
"""
from prometheus_client import Counter, Histogram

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