"""
Prometheus metrics definitions for the Churn Prediction API.
"""
from prometheus_client import Gauge, Counter, Histogram

# Counter for total prediction requests, labeled by status and endpoint
PREDICTION_REQUESTS = Counter(
    'churn_predictions_total',
    'Total number of prediction requests',
    ['status', 'endpoint']  # ✅ Adicionado 'endpoint' para compatibilidade com main.py
)

# Histogram for prediction latency in seconds
PREDICTION_LATENCY = Histogram(
    'churn_prediction_latency_seconds',
    'Time taken for prediction in seconds',
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)  # ✅ Buckets explícitos para melhor resolução
)

# Métricas de Drift (Fase 12)
DRIFT_PSI_GAUGE = Gauge(
    'churn_drift_psi',
    'Real-time anomaly score (0.0 to 1.0) based on percentile deviation (q10/q90) per feature. '
    'Serves as an early warning system; true batch PSI is planned for Phase 15.',  # ✅ Descrição tecnicamente precisa e honesta
    ['feature']
)

DRIFT_ALERTS = Counter(
    'churn_drift_alerts_total',
    'Total number of drift/anomaly alerts triggered (value outside q10-q90 range)'  # ✅ Descrição atualizada
)