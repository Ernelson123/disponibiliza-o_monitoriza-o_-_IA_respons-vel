"""
Model training and evaluation module.
Handles stratified splitting, model training, and metric calculation.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    average_precision_score, recall_score, accuracy_score, 
    roc_auc_score, f1_score
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier

from churn.preprocessing import build_preprocessor

def train_and_evaluate(
    df: pd.DataFrame, 
    target_col: str = 'Churn', 
    random_state: int = 42
) -> tuple[pd.DataFrame, Pipeline]:
    """
    Splits data, trains models, and evaluates them.
    Returns a DataFrame with metrics and the best Pipeline.
    """
    # 1. Prepare data (Map 'Yes'/'No' to 1/0)
    y = df[target_col].map({'Yes': 1, 'No': 0})
    X = df.drop(columns=[target_col, 'customerID'])

    # 2. Stratified Split (Crucial to maintain 27/73 ratio)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )

    # 3. Define Models
    # class_weight='balanced' is our defense against the 27/73 imbalance
    models = {
        'Dummy': DummyClassifier(strategy='most_frequent'),
        'LogisticRegression': LogisticRegression(
            class_weight='balanced', max_iter=1000, random_state=random_state
        ),
        'RandomForest': RandomForestClassifier(
            class_weight='balanced', n_estimators=100, random_state=random_state
        )
    }

    results = []
    best_pipeline = None
    best_pr_auc = -1.0

    # 4. Train and Evaluate
    for name, model in models.items():
        # Create a full pipeline: Preprocessing + Classifier
        pipeline = Pipeline([
            ('preprocessor', build_preprocessor()),
            ('classifier', model)
        ])
        
        # Fit ONLY on training data (prevents data leakage)
        pipeline.fit(X_train, y_train)
        
        # Predictions and probabilities
        y_pred = pipeline.predict(X_test)
        
        # DummyClassifier com 'most_frequent' pode não ter predict_proba consistente
        # Protegemos com try/except para não crashar
        try:
            y_proba = pipeline.predict_proba(X_test)[:, 1]
            has_proba = True
        except (AttributeError, NotImplementedError):
            has_proba = False
            y_proba = None

        # ✅ MELHORADO: Usar average_precision_score (consistente com evaluate.py)
        rec = recall_score(y_test, y_pred)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        if has_proba:
            # ✅ CONSISTENTE com evaluate.py
            pr_auc = average_precision_score(y_test, y_proba)
            roc_auc = roc_auc_score(y_test, y_proba)
        else:
            # Para o Dummy, calcular métricas sem probabilidades
            pr_auc = 0.0
            roc_auc = 0.0

        results.append({
            'model': name,
            'pr_auc': round(pr_auc, 4),
            'roc_auc': round(roc_auc, 4),
            'recall': round(rec, 4),
            'f1_score': round(f1, 4),  # ✅ NOVO
            'accuracy': round(acc, 4)
        })

        # Track the best model based on PR-AUC (our primary metric)
        if pr_auc > best_pr_auc:
            best_pr_auc = pr_auc
            best_pipeline = pipeline

    return pd.DataFrame(results), best_pipeline