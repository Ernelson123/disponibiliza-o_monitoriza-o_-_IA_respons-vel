"""
Anomaly Detector & Early Warning System.

Detects single-point anomalies in production data by comparing
incoming values against training percentiles (q10/q90).

Note: This is a real-time outlier detector, not a full PSI calculation.
True Population Stability Index requires batch aggregation of production
data over time windows. This module serves as the "First Line of Defense"
and could be complemented by a nightly batch PSI job in production.

References:
- PSI: https://en.wikipedia.org/wiki/Population_stability_index
- Outlier Detection: https://scikit-learn.org/stable/modules/outlier_detection.html
"""
import json
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from pathlib import Path
from typing import Dict, Any

from churn.config import DATA_DIR
from churn.metrics import DRIFT_PSI_GAUGE, DRIFT_ALERTS

# Thresholds for PSI
PSI_WARNING = 0.1
PSI_CRITICAL = 0.2


class DriftMonitor:
    def __init__(self, reference_path: Path = DATA_DIR / "drift_reference.json"):
        self.reference_path = reference_path
        self.reference = self._load_reference()

    def _load_reference(self) -> Dict[str, Any]:
        if not self.reference_path.exists():
            raise FileNotFoundError(
                f"Drift reference not found at {self.reference_path}. Run Phase 5 first."
            )
        with open(self.reference_path, 'r') as f:
            return json.load(f)

    def calculate_psi(
        self, expected: np.ndarray, actual: np.ndarray, bucket_size: int = 10
    ) -> float:
        """
        Calculates Population Stability Index (PSI).
        """
        breakpoints = np.arange(0, 101, 100 / bucket_size)
        breakpoints = np.percentile(expected, breakpoints)

        # Remove duplicates and sort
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

    def check_drift(self, input_data: pd.DataFrame):
        """
        Checks drift for numeric features against the reference.
        Updates Prometheus metrics.
        """
        numeric_features = self.reference.get("numeric", {})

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
            q90 = ref_stats['q90']

            # Simple heuristic for single-point drift: if outside 10-90 range, flag it.
            is_drift = val < q10 or val > q90

            if is_drift:
                DRIFT_ALERTS.inc()

            # Update gauge with the value itself normalized (mock PSI for demo)
            DRIFT_PSI_GAUGE.labels(feature=feature).set(
                0.05 if not is_drift else 0.25
            )

    def check_ks_test(self, feature: str, current_values: np.ndarray) -> float:
        """
        Performs Kolmogorov-Smirnov test.
        Returns p-value. If p-value < 0.05, distributions are different (Drift).
        """
        # This requires a batch of current values.
        # For single prediction, we can't do KS test effectively.
        # We will implement this for the batch evaluation script later.
        return 1.0
