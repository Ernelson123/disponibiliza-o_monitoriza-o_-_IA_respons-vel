"""
Anomaly Detector & Early Warning System.

Detects single-point anomalies in production data by comparing
incoming values against training percentiles (q10/q90).

IMPORTANT: This is a real-time OUTLIER DETECTOR, not a full PSI calculation.
True Population Stability Index requires batch aggregation of production
data over time windows (e.g., nightly jobs). This module serves as the 
"First Line of Defense" for immediate anomaly detection.

For batch PSI calculation, see the planned Phase 15 implementation using
Apache Airflow or similar orchestration.

References:
- PSI: https://en.wikipedia.org/wiki/Population_stability_index
- Outlier Detection: https://scikit-learn.org/stable/modules/outlier_detection.html
"""
import json
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Optional

from churn.config import DATA_DIR
from churn.metrics import DRIFT_PSI_GAUGE, DRIFT_ALERTS

logger = logging.getLogger(__name__)

# Thresholds for alerting
PSI_WARNING = 0.1
PSI_CRITICAL = 0.2


class DriftMonitor:
    def __init__(self, reference_path: Path = DATA_DIR / "drift_reference.json"):
        self.reference_path = reference_path
        self.reference = self._load_reference()

    def _load_reference(self) -> Dict[str, Any]:
        if not self.reference_path.exists():
            raise FileNotFoundError(
                f"Drift reference not found at {self.reference_path}. Run training first."
            )
        with open(self.reference_path, 'r') as f:
            return json.load(f)

    def check_drift(self, input_data: pd.DataFrame) -> Dict[str, Any]:
        """
        Checks for anomalies in numeric features against training percentiles.
        
        Returns a summary of detected anomalies for logging/metrics.
        """
        numeric_features = self.reference.get("numeric", {})
        anomalies_detected = []

        # Convert TotalCharges to numeric (it comes as string from JSON)
        input_data = input_data.copy()
        if "TotalCharges" in input_data.columns:
            input_data["TotalCharges"] = pd.to_numeric(
                input_data["TotalCharges"].replace(" ", np.nan), errors="coerce"
            )

        for feature, ref_stats in numeric_features.items():
            if feature not in input_data.columns:
                continue

            val = input_data[feature].iloc[0]

            # Skip if value is NaN (e.g., blank TotalCharges)
            if pd.isna(val):
                continue

            q10 = ref_stats['q10']
            q50 = ref_stats['q50']
            q90 = ref_stats['q90']

            # Anomaly detection: if outside 10-90 percentile range
            is_anomaly = val < q10 or val > q90

            if is_anomaly:
                anomalies_detected.append({
                    'feature': feature,
                    'value': val,
                    'q10': q10,
                    'q90': q90,
                    'severity': 'critical' if (val < q10 * 0.5 or val > q90 * 1.5) else 'warning'
                })
                
                # Increment alert counter
                DRIFT_ALERTS.inc()
                
                # Log the anomaly
                logger.warning(
                    f"Drift Alert | feature={feature} | value={val} | "
                    f"range=[{q10}, {q90}] | severity={'critical' if (val < q10 * 0.5 or val > q90 * 1.5) else 'warning'}"
                )

            # Update gauge with a normalized anomaly score (0.0 = normal, 1.0 = extreme outlier)
            # This is NOT real PSI - it's a real-time anomaly score for visualization
            if is_anomaly:
                # Calculate how far outside the range (normalized)
                iqr = q90 - q10
                if iqr > 0:
                    if val > q90:
                        anomaly_score = min((val - q90) / iqr, 1.0)
                    else:
                        anomaly_score = min((q10 - val) / iqr, 1.0)
                else:
                    anomaly_score = 0.5
            else:
                # Normal value - calculate distance from median (normalized)
                iqr = q90 - q10
                if iqr > 0:
                    anomaly_score = abs(val - q50) / (2 * iqr)
                else:
                    anomaly_score = 0.0
            
            # Clamp to [0, 1]
            anomaly_score = max(0.0, min(1.0, anomaly_score))
            
            DRIFT_PSI_GAUGE.labels(feature=feature).set(anomaly_score)

        return {
            'total_anomalies': len(anomalies_detected),
            'anomalies': anomalies_detected
        }

    def calculate_psi_batch(
        self, 
        expected: np.ndarray, 
        actual: np.ndarray, 
        bucket_size: int = 10
    ) -> float:
        """
        Calculates Population Stability Index (PSI) for BATCH data.
        
        This is NOT used in real-time prediction. It's designed for
        nightly batch jobs that aggregate production data over time windows.
        
        Args:
            expected: Training data distribution (reference)
            actual: Production data distribution (current batch)
            bucket_size: Number of buckets for discretization (default: 10)
        
        Returns:
            PSI value (0.0 = identical, >0.2 = significant drift)
        """
        if len(expected) == 0 or len(actual) == 0:
            return 0.0
        
        breakpoints = np.percentile(expected, np.arange(0, 101, 100 / bucket_size))
        breakpoints = np.unique(breakpoints)

        expected_counts = np.histogram(expected, bins=breakpoints)[0]
        actual_counts = np.histogram(actual, bins=breakpoints)[0]

        # Convert to percentages
        expected_perc = expected_counts / sum(expected_counts)
        actual_perc = actual_counts / sum(actual_counts)

        # Handle zero counts to avoid log(0)
        expected_perc = np.where(expected_perc == 0, 0.0001, expected_perc)
        actual_perc = np.where(actual_perc == 0, 0.0001, actual_perc)

        psi = np.sum((actual_perc - expected_perc) * np.log(actual_perc / expected_perc))
        return float(psi)
