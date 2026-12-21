"""
Generate a synthetic dataset for CI/CD pipelines.
This ensures the training pipeline can be tested without exposing the real IBM dataset.

FAIRNESS NOTE: gender and SeniorCitizen are included in the synthetic data
for schema compatibility, but are EXCLUDED from training (see preprocessing.py).
"""
import pandas as pd
import numpy as np
from pathlib import Path
from churn.config import DATA_DIR


def generate_synthetic_dataset(output_path: Path = None, n: int = 100, seed: int = 42):
    """
    Generates a synthetic Telco Churn-like dataset with the same schema as the real one.
    """
    if output_path is None:
        output_path = DATA_DIR / "raw" / "telco_churn.csv"
    
    np.random.seed(seed)
    
    df = pd.DataFrame({
        'customerID': [f'CUST_{i}' for i in range(n)],
        'gender': np.random.choice(['Male', 'Female'], n),
        'SeniorCitizen': np.random.randint(0, 2, n),
        'Partner': np.random.choice(['Yes', 'No'], n),
        'Dependents': np.random.choice(['Yes', 'No'], n),
        'tenure': np.random.randint(0, 72, n),
        'PhoneService': np.random.choice(['Yes', 'No'], n),
        'MultipleLines': np.random.choice(['Yes', 'No', 'No phone service'], n),
        'InternetService': np.random.choice(['DSL', 'Fiber optic', 'No'], n),
        'OnlineSecurity': np.random.choice(['Yes', 'No', 'No internet service'], n),
        'OnlineBackup': np.random.choice(['Yes', 'No', 'No internet service'], n),
        'DeviceProtection': np.random.choice(['Yes', 'No', 'No internet service'], n),
        'TechSupport': np.random.choice(['Yes', 'No', 'No internet service'], n),
        'StreamingTV': np.random.choice(['Yes', 'No', 'No internet service'], n),
        'StreamingMovies': np.random.choice(['Yes', 'No', 'No internet service'], n),
        'Contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], n),
        'PaperlessBilling': np.random.choice(['Yes', 'No'], n),
        'PaymentMethod': np.random.choice(
            ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'], n
        ),
        'MonthlyCharges': np.random.uniform(20, 120, n).round(2),
        'TotalCharges': np.random.uniform(20, 8000, n).round(2).astype(str),
        'Churn': np.random.choice(['Yes', 'No'], n, p=[0.27, 0.73])
    })
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"✅ Synthetic dataset generated: {len(df)} rows → {output_path}")
    return df


if __name__ == "__main__":
    generate_synthetic_dataset()