"""
Script to run the training pipeline, log results, save the best model, 
and generate the statistical reference for drift detection.
"""
import sys
from pathlib import Path
import json
import pandas as pd
import skops.io as sio
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    average_precision_score, roc_auc_score, recall_score, 
    accuracy_score, f1_score
)

# Add project root to path so we can import 'churn'
sys.path.append(str(Path(__file__).resolve().parent.parent))

from churn.data import DatasetLoader
from churn.preprocessing import build_preprocessor, create_drift_reference
from churn.config import DATA_DIR, MODELS_DIR, REPORTS_DIR, RANDOM_STATE

def main():
    print("🚀 Starting Model Training (Phase 7)...")
    
    # 1. Load Data
    data_path = DATA_DIR / "raw" / "telco_churn.csv"
    print(f"📂 Loading data from {data_path}...")
    df = DatasetLoader.load(data_path)
    
    # 2. Prepare data
    y = df['Churn'].map({'Yes': 1, 'No': 0})
    X = df.drop(columns=['Churn', 'customerID'])
    
    # Stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    
    # 3. Train Logistic Regression (our chosen best model)
    print("🧠 Training Logistic Regression with class_weight='balanced'...")
    lr_pipeline = Pipeline([
        ('preprocessor', build_preprocessor()),
        ('classifier', LogisticRegression(
            class_weight='balanced', 
            max_iter=1000, 
            random_state=RANDOM_STATE
        ))
    ])
    
    lr_pipeline.fit(X_train, y_train)
    
    # 4. Evaluate
    y_pred = lr_pipeline.predict(X_test)
    y_proba = lr_pipeline.predict_proba(X_test)[:, 1]
    
    # ✅ MELHORADO: Usar average_precision_score (padrão oficial) em vez de auc(recall, precision)
    pr_auc = average_precision_score(y_test, y_proba)
    roc_auc = roc_auc_score(y_test, y_proba)
    rec = recall_score(y_test, y_pred)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred) # ✅ NOVO: Adicionado F1-Score
    
    print(f"\n📊 Logistic Regression Results:")
    print(f"   PR-AUC:   {pr_auc:.4f} ← Primary metric")
    print(f"   ROC-AUC:  {roc_auc:.4f}")
    print(f"   Recall:   {rec:.4f}")
    print(f"   F1-Score: {f1:.4f}")
    print(f"   Accuracy: {acc:.4f}")
    
    # 5. Save Results to CSV
    reports_dir = REPORTS_DIR
    reports_dir.mkdir(parents=True, exist_ok=True)
    metrics_df = pd.DataFrame([{
        'model': 'LogisticRegression',
        'pr_auc': round(pr_auc, 4),
        'roc_auc': round(roc_auc, 4),
        'recall': round(rec, 4),
        'f1_score': round(f1, 4), # ✅ NOVO
        'accuracy': round(acc, 4)
    }])
    metrics_path = reports_dir / "experimentos.csv"
    metrics_df.to_csv(metrics_path, index=False)
    print(f"\n📊 Metrics saved to {metrics_path}")
    
    # 6. Save Best Model securely with skops
    models_dir = MODELS_DIR
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "best_model_LogisticRegression.skops"
    
    sio.dump(lr_pipeline, model_path)
    print(f"🏆 Best model (LogisticRegression) saved securely to {model_path}")

    # 7. ✅ NOVO: Generate Drift Reference from TRAINING data (MLOps Best Practice)
    print("\n📏 Generating Drift Reference from training data (to prevent data leakage)...")
    drift_path = DATA_DIR / "drift_reference.json"
    create_drift_reference(X_train, drift_path)
    print(f"🛡️ Drift reference saved to {drift_path}")

if __name__ == "__main__":
    main()