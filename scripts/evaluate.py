"""
Script to evaluate the best model, tune the decision threshold, 
and generate the final classification report.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import skops.io as sio
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix, classification_report, precision_score, 
    recall_score, f1_score
)

# Add project root to path so we can import 'churn'
sys.path.append(str(Path(__file__).resolve().parent.parent))

from churn.data import DatasetLoader
from churn.config import DATA_DIR, MODELS_DIR, REPORTS_DIR, RANDOM_STATE

def main():
    print("🚀 Starting Model Evaluation & Threshold Tuning (Phase 8)...")
    
    # 1. Load the saved model securely
    model_path = MODELS_DIR / "best_model_LogisticRegression.skops"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}. Run Phase 7 first.")
    
    print(f"📂 Loading model from {model_path}...")
    # Get the list of types inside the file and explicitly trust them
    untrusted_types = sio.get_untrusted_types(file=str(model_path))
    pipeline = sio.load(model_path, trusted=untrusted_types)
    
    # 🔍 DEBUG: Check what model we actually loaded
    classifier_type = type(pipeline.named_steps['classifier']).__name__
    print(f"🔍 [DEBUG] Loaded classifier type: {classifier_type}")
    
    # 2. Load Data and Split (Must match Phase 7 exactly)
    data_path = DATA_DIR / "raw" / "telco_churn.csv"
    print(f"📂 Loading data from {data_path}...")
    df = DatasetLoader.load(data_path)
    
    y = df['Churn'].map({'Yes': 1, 'No': 0})
    X = df.drop(columns=['Churn', 'customerID'])
    
    # Stratified split with the same random_state
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    
    # 3. Get Probabilities
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    
    # 🔍 DEBUG: Check probability distribution
    print(f"🔍 [DEBUG] y_proba stats: min={y_proba.min():.4f}, max={y_proba.max():.4f}, mean={y_proba.mean():.4f}")
    print(f"🔍 [DEBUG] y_test value counts:\n{y_test.value_counts()}")
    
    # 4. Threshold Tuning — Business-driven selection
    print("\n--- Threshold Analysis ---")
    print(f"{'Threshold':<10} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10}")
    print("-" * 45)
    
    # BUSINESS RULE: Maximize Recall subject to Precision >= 0.40
    MIN_PRECISION = 0.40
    best_threshold = 0.5
    best_recall = 0.0
    best_f1 = 0.0  # <-- Inicializar a variável
    best_p = 0.0
    
    for threshold in np.arange(0.1, 0.51, 0.05):
        y_pred_temp = (y_proba >= threshold).astype(int)
        p = precision_score(y_test, y_pred_temp, zero_division=0)
        r = recall_score(y_test, y_pred_temp, zero_division=0)
        f1 = f1_score(y_test, y_pred_temp, zero_division=0)
        print(f"{threshold:<10.2f} | {p:<10.3f} | {r:<10.3f} | {f1:<10.3f}")
        
        # Select threshold with highest recall that maintains acceptable precision
        if p >= MIN_PRECISION and r > best_recall:
            best_recall = r
            best_threshold = threshold
            best_f1 = f1  # <-- Guardar o F1 correspondente à melhor escolha
            best_p = p
    
    print(f"\n🎯 Selected Threshold: {best_threshold:.2f}")
    print(f"   → Recall: {best_recall:.3f} (catches {int(best_recall*100)}% of churners)")
    print(f"   → Precision: {best_p:.3f} (meets the >= {MIN_PRECISION} business floor)")
    print("   → Business rationale: FN cost >> FP cost. We accept more false alarms "
          "to minimize lost customers.")
   
    
    # 5. Final Evaluation with Selected Threshold
    y_pred_final = (y_proba >= best_threshold).astype(int)
    
    print("\n--- Final Classification Report ---")
    # Added zero_division=0 to suppress the warning
    print(classification_report(y_test, y_pred_final, target_names=['No Churn (0)', 'Churn (1)'], zero_division=0))
    
    print("--- Confusion Matrix ---")
    print("              Predicted No   Predicted Yes")
    cm = confusion_matrix(y_test, y_pred_final)
    print(f"Actual No     {cm[0][0]:<15} {cm[0][1]}")
    print(f"Actual Yes    {cm[1][0]:<15} {cm[1][1]}")
    
    # Save metrics to a text file for the report
    reports_dir = REPORTS_DIR
    reports_dir.mkdir(parents=True, exist_ok=True)
    with open(reports_dir / "evaluation_report.txt", "w") as f:
        f.write(f"Model: {classifier_type}\n")
        f.write(f"Selected Threshold: {best_threshold}\n")
        f.write(f"F1-Score: {best_f1:.4f}\n\n")
        f.write("Classification Report:\n")
        f.write(classification_report(y_test, y_pred_final, target_names=['No Churn', 'Churn'], zero_division=0))
        f.write("\nConfusion Matrix:\n")
        f.write(str(cm))
        
    print(f"📊 Evaluation report saved to {reports_dir / 'evaluation_report.txt'}")

if __name__ == "__main__":
    main()