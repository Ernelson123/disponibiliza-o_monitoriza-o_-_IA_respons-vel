"""
Evaluation: uses the configured (train-derived) threshold.
The test set is evaluated exactly once; no threshold tuning happens here.
"""
import numpy as np
import skops.io as sio
from sklearn.metrics import (accuracy_score, average_precision_score,
                             classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

from churn.config import (DATA_DIR, MODELS_DIR, RANDOM_STATE, REPORTS_DIR,
                          DECISION_THRESHOLD)
from churn.data import DatasetLoader
from churn.api.service import ALLOWED_SKOPS_TYPES


def main():
    print("🚀 Evaluation (threshold from config; test evaluated once)...")
    df = DatasetLoader.load(DATA_DIR / "raw" / "telco_churn.csv")
    X = df.drop(columns=["Churn"])
    y = (df["Churn"] == "Yes").astype(int).to_numpy()
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    path = MODELS_DIR / "best_model_LogisticRegression.skops"
    untrusted = sio.get_untrusted_types(file=str(path))
    unauthorized = set(untrusted) - set(ALLOWED_SKOPS_TYPES)
    if unauthorized:
        raise RuntimeError(f"Unauthorized model types: {unauthorized}")
    pipeline = sio.load(path, trusted=ALLOWED_SKOPS_TYPES)

    p = pipeline.predict_proba(X_test)[:, 1]
    pred = p >= DECISION_THRESHOLD
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()

    pr = average_precision_score(y_test, p)
    roc = roc_auc_score(y_test, p)
    rec = recall_score(y_test, pred)
    prec = precision_score(y_test, pred, zero_division=0)
    f1 = f1_score(y_test, pred)
    acc = accuracy_score(y_test, pred)

    report = classification_report(y_test, pred, target_names=["No Churn", "Churn"], zero_division=0)
    lines = [
        "EVALUATION REPORT (test evaluated once; threshold from config)",
        f"threshold: {DECISION_THRESHOLD:.2f}",
        f"PR-AUC: {pr:.4f}",
        f"ROC-AUC: {roc:.4f}",
        f"Recall: {rec:.4f}",
        f"Precision: {prec:.4f}",
        f"F1: {f1:.4f}",
        f"Accuracy: {acc:.4f}",
        f"Confusion: TN={tn} FP={fp} FN={fn} TP={tp}",
        f"alert_rate: {(fp + tp) / len(y_test):.2%}",
        f"mean_predicted_prob: {p.mean():.3f} (prevalence {y_test.mean():.3f})",
        "",
        report,
    ]
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "evaluation_report.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"📊 Saved to {REPORTS_DIR / 'evaluation_report.txt'}")


if __name__ == "__main__":
    main()