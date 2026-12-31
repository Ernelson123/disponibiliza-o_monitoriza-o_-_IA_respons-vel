"""
Offline training pipeline (CRISP-DM phases 7-8).

Methodology (review-corrected):
- Threshold chosen by cross-validation on TRAIN (out-of-fold), never on test.
- Test evaluated exactly ONCE at the end.
- No class_weight='balanced' -> naturally calibrated probabilities.
- Realistic cost model: retention rate < 1 and a team-capacity constraint,
  so we do not alert an operationally impossible fraction of customers.
- experimentos.csv has a FIXED schema; one row per run; legacy malformed
  files are rebuilt instead of appended to.
"""
import json
import os

import numpy as np
import pandas as pd
import skops.io as sio
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline

from churn.config import DATA_DIR, MODELS_DIR, RANDOM_STATE, REPORTS_DIR
from churn.data import DatasetLoader
from churn.preprocessing import build_preprocessor, create_drift_reference

# Business assumptions (EUR).
FN_COST = 500.0          # lost lifetime value when a churner is missed
FP_COST = 20.0           # cost of a retention discount
RETENTION_RATE = float(os.getenv("RETENTION_RATE", 0.3))   # prob. a discount retains a churner
TEAM_CAPACITY = float(os.getenv("TEAM_CAPACITY", 0.25))    # max fraction of customers contactable

# Fixed CSV schema (never changes between runs).
CSV_COLUMNS = [
    "model", "threshold_cv_train", "pr_auc", "roc_auc", "recall",
    "precision", "f1", "accuracy", "baseline_pr_auc",
    "retention_rate", "team_capacity",
]


def business_cost(y_true, probs, threshold):
    pred = probs >= threshold
    tp = int(np.sum((y_true == 1) & pred))
    fn = int(np.sum((y_true == 1) & ~pred))
    fp = int(np.sum((y_true == 0) & pred))
    # Alerted churner: pay discount, retain only with prob r.
    tp_cost = FP_COST + (1 - RETENTION_RATE) * FN_COST
    return tp * tp_cost + fn * FN_COST + fp * FP_COST


def choose_threshold_cv(y_train, oof_probs):
    grid = np.arange(0.05, 0.95, 0.01)
    best_t, best_cost = None, float("inf")
    for t in grid:
        alert_rate = float(np.mean(oof_probs >= t))
        if alert_rate > TEAM_CAPACITY:      # respect team capacity
            continue
        c = business_cost(y_train, oof_probs, t)
        if c < best_cost:
            best_cost, best_t = c, float(t)
    if best_t is None:                       # capacity too tight: use smallest alert rate
        best_t = float(grid[-1])
    return best_t


def append_experiment(row: dict) -> None:
    """Append exactly one row with a fixed schema; rebuild legacy malformed files."""
    csv_path = REPORTS_DIR / "experimentos.csv"
    new = pd.DataFrame([row], columns=CSV_COLUMNS)
    if csv_path.exists():
        try:
            old = pd.read_csv(csv_path)
            if list(old.columns) != CSV_COLUMNS:
                raise ValueError("schema mismatch -> rebuild")
            new = pd.concat([old, new], ignore_index=True)
        except Exception:
            pass  # malformed legacy file -> start clean
    new.to_csv(csv_path, index=False)


def main():
    print("🚀 Training (CV threshold on train, capacity-constrained, test once)...")
    df = DatasetLoader.load(DATA_DIR / "raw" / "telco_churn.csv")
    X = df.drop(columns=["Churn"])
    y = (df["Churn"] == "Yes").astype(int).to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    def make_pipeline():
        return Pipeline([
            ("preprocessor", build_preprocessor()),
            ("classifier", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof = cross_val_predict(make_pipeline(), X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    threshold = choose_threshold_cv(y_train, oof)
    print(f"🎚️  CV threshold (train, capacity<={TEAM_CAPACITY:.0%}): {threshold:.2f}")

    pipeline = make_pipeline()
    pipeline.fit(X_train, y_train)

    p = pipeline.predict_proba(X_test)[:, 1]
    pred = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    pr = average_precision_score(y_test, p)
    roc = roc_auc_score(y_test, p)
    rec = recall_score(y_test, pred)
    prec = precision_score(y_test, pred, zero_division=0)
    f1 = f1_score(y_test, pred)
    acc = accuracy_score(y_test, pred)
    dummy_pr = average_precision_score(
        y_test, DummyClassifier(strategy="prior").fit(X_train, y_train).predict_proba(X_test)[:, 1]
    )

    print("\n📊 Test (evaluated once):")
    print(f"   PR-AUC {pr:.4f} (baseline {dummy_pr:.4f}) | ROC-AUC {roc:.4f}")
    print(f"   Recall {rec:.4f} | Precision {prec:.4f} | F1 {f1:.4f} | Acc {acc:.4f}")
    print(f"   TN={tn} FP={fp} FN={fn} TP={tp} | alert_rate={(fp+tp)/len(y_test):.2%}")
    print(f"   Mean prob {p.mean():.3f} (prevalence {y_test.mean():.3f})")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    sio.dump(pipeline, MODELS_DIR / "best_model_LogisticRegression.skops")

    append_experiment({
        "model": "LogisticRegression", "threshold_cv_train": threshold,
        "pr_auc": pr, "roc_auc": roc, "recall": rec, "precision": prec,
        "f1": f1, "accuracy": acc, "baseline_pr_auc": dummy_pr,
        "retention_rate": RETENTION_RATE, "team_capacity": TEAM_CAPACITY,
    })
    (REPORTS_DIR / "chosen_threshold.json").write_text(json.dumps({"threshold": threshold}, indent=2))
    create_drift_reference(X_train, DATA_DIR / "drift_reference.json")
    print(f"\n➡️  Set DECISION_THRESHOLD={threshold:.2f} in .env")


if __name__ == "__main__":
    main()