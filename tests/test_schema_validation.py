"""
Hybrid Validation: Ensures the synthetic dataset generator produces data
that is structurally identical to the real IBM Telco Churn dataset.
"""
import pytest
import pandas as pd
from pathlib import Path
import tempfile

from churn.config import DATA_DIR
from churn.data import DatasetLoader
from scripts.generate_synthetic import generate_synthetic_dataset


def test_synthetic_schema_matches_real():
    """
    Validates that the synthetic generator produces data compatible with the real schema.
    Skips if the real dataset is not present (e.g., in CI environments).
    """
    real_path = DATA_DIR / "raw" / "telco_churn.csv"
    
    # Skip if real dataset is missing (expected in CI)
    if not real_path.exists():
        pytest.skip("Real dataset not available. Skipping schema comparison.")

    # 1. Load Real Data
    df_real = DatasetLoader.load(real_path)

    # 2. Generate Synthetic Data (using a temp file)
    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    try:
        # Generate with n=1000 to ensure better category coverage for validation
        df_synth = generate_synthetic_dataset(output_path=tmp_path, n=1000)
        
        # 3. Validate Columns (Must be identical)
        assert set(df_real.columns) == set(df_synth.columns), \
            f"Column mismatch: {set(df_real.columns) ^ set(df_synth.columns)}"
        
        # 4. Validate Critical Data Types (using flexible string check)
        # TotalCharges must be string type (object or StringDtype)
        assert pd.api.types.is_string_dtype(df_synth['TotalCharges']), \
            "TotalCharges must be string type"
        
        # SeniorCitizen must be integer
        assert pd.api.types.is_integer_dtype(df_synth['SeniorCitizen']), \
            "SeniorCitizen must be integer"
        
        # Churn must be string type
        assert pd.api.types.is_string_dtype(df_synth['Churn']), \
            "Churn must be string type"

        # 5. Validate Value Ranges (Sanity Check)
        assert df_synth['tenure'].min() >= 0, "Tenure cannot be negative"
        assert df_synth['MonthlyCharges'].min() >= 0, "MonthlyCharges cannot be negative"

    finally:
        # Cleanup temp file
        if tmp_path.exists():
            tmp_path.unlink()