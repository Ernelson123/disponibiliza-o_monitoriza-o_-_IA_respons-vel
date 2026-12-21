"""
Drift Monitor: window-based anomaly detection.

Accumulates recent requests in a sliding window and compares the window against
the training reference (q10/q90). Alerts only when a large fraction of the window
falls outside the training range, avoiding per-client false positives on normal data.
"""
import json
import logging
from collections import deque
from typing import Any, Dict

import pandas as pd

from churn.config import DATA_DIR, DRIFT_WINDOW_SIZE, PSI_ALERT_THRESHOLD
from churn.metrics import DRIFT_PSI_GAUGE, DRIFT_ALERTS

logger = logging.getLogger(__name__)

MIN_SAMPLES = 10  # minimum requests before the window is evaluated


class DriftMonitor:
    def __init__(self):
        self.reference_path = DATA_DIR / "drift_reference.json"
        self.reference = self._load_reference()
        self.window = deque(maxlen=DRIFT_WINDOW_SIZE)
        self.numeric_features = ["tenure", "MonthlyCharges", "TotalCharges"]

    def _load_reference(self) -> Dict[str, Any]:
        if not self.reference_path.exists():
            logger.warning("Drift reference not found; monitoring disabled.")
            return {"numeric": {}, "categorical": {}}
        with open(self.reference_path, "r") as f:
            return json.load(f)

    def check_drift(self, df_input: pd.DataFrame) -> None:
        for _, row in df_input.iterrows():
            self.window.append(row.to_dict())
        if len(self.window) < MIN_SAMPLES:
            return
        self._evaluate_window(pd.DataFrame(list(self.window)))

    def _evaluate_window(self, window_df: pd.DataFrame) -> None:
        for col in self.numeric_features:
            ref = self.reference.get("numeric", {}).get(col)
            if not ref:
                continue
            values = pd.to_numeric(window_df[col], errors="coerce").dropna()
            if len(values) == 0:
                continue
            q10, q90 = ref["q10"], ref["q90"]
            score = float(((values < q10) | (values > q90)).mean())
            DRIFT_PSI_GAUGE.labels(feature=col).set(score)
            if score > PSI_ALERT_THRESHOLD:
                logger.warning(
                    "Drift Alert | feature=%s | outside_range=%.2f | threshold=%.2f",
                    col, score, PSI_ALERT_THRESHOLD,
                )
                DRIFT_ALERTS.inc()