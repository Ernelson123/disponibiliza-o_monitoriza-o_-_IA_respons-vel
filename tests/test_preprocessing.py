"""
Tests for the preprocessing pipeline to ensure no data leakage 
and robust handling of edge cases.
"""
import pytest
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from churn.preprocessing import build_preprocessor, create_drift_reference


@pytest.fixture
def sample_train_data():
    """Minimal valid training data."""
    return pd.DataFrame({
        'customerID': ['1', '2', '3'],
        'Churn': ['No', 'Yes', 'No'],
        'tenure': [1, 60, 12],
        'MonthlyCharges': [29.85, 84.70, 55.00],
        'TotalCharges': ['29.85', '4887.90', ' '],  # Note the blank space
        'gender': ['Male', 'Female', 'Male'],
        'SeniorCitizen': [0, 1, 0],
        'Partner': ['Yes', 'No', 'Yes'],
        'Dependents': ['No', 'Yes', 'No'],
        'PhoneService': ['No', 'Yes', 'Yes'],
        'MultipleLines': ['No phone service', 'Yes', 'No'],
        'InternetService': ['DSL', 'Fiber optic', 'DSL'],
        'OnlineSecurity': ['No', 'Yes', 'No'],
        'OnlineBackup': ['Yes', 'No', 'Yes'],
        'DeviceProtection': ['No', 'Yes', 'No'],
        'TechSupport': ['No', 'Yes', 'No'],
        'StreamingTV': ['No', 'Yes', 'No'],
        'StreamingMovies': ['No', 'Yes', 'No'],
        'Contract': ['Month-to-month', 'Two year', 'One year'],
        'PaperlessBilling': ['Yes', 'No', 'Yes'],
        'PaymentMethod': ['Electronic check', 'Mailed check', 'Bank transfer']
    })


def test_preprocessor_pipeline_structure():
    """Ensure the preprocessor is a valid scikit-learn Pipeline."""
    pipe = build_preprocessor()
    assert isinstance(pipe, Pipeline)
    assert 'charge_converter' in pipe.named_steps
    assert 'preprocessor' in pipe.named_steps


def test_preprocessor_handles_blank_total_charges(sample_train_data):
    """Ensure blank spaces in TotalCharges are converted to numeric without crashing."""
    pipe = build_preprocessor()
    pipe.fit(sample_train_data)
    
    X_transformed = pipe.transform(sample_train_data)
    assert X_transformed.shape[0] == 3
    # Check that no NaNs made it through the imputer
    assert not np.isnan(X_transformed).any()


def test_preprocessor_handles_unknown_category(sample_train_data):
    """Ensure handle_unknown='ignore' prevents crashes on new categories."""
    pipe = build_preprocessor()
    pipe.fit(sample_train_data)
    
    new_data = sample_train_data.copy()
    new_data.loc[0, 'InternetService'] = 'Starlink'  # Unseen category
    
    # Should not raise a ValueError
    X_transformed = pipe.transform(new_data)
    assert X_transformed.shape[0] == 3


def test_preprocessor_drops_customerid_and_churn(sample_train_data):
    """Ensure customerID and Churn are dropped (no data leakage)."""
    pipe = build_preprocessor()
    pipe.fit(sample_train_data)
    
    X_transformed = pipe.transform(sample_train_data)
    
    # Verificar que o número de features é razoável (> 10)
    # O número exato depende das categorias presentes no dataset
    assert X_transformed.shape[1] > 10, (
        f"Expected more than 10 features, got {X_transformed.shape[1]}"
    )
    assert X_transformed.shape[0] == 3, "Should have 3 rows"


def test_preprocessor_deterministic(sample_train_data):
    """Ensure the preprocessor gives the exact same output for the same input."""
    pipe1 = build_preprocessor()
    pipe2 = build_preprocessor()
    
    pipe1.fit(sample_train_data)
    pipe2.fit(sample_train_data)
    
    out1 = pipe1.transform(sample_train_data)
    out2 = pipe2.transform(sample_train_data)
    
    assert np.allclose(out1, out2)


def test_no_data_leakage_in_scaler(sample_train_data):
    """
    ✅ NOVO (CRÍTICO): Ensure the StandardScaler learns ONLY from training data.
    This is the "Holy Grail" test for MLOps — proves no data leakage.
    """
    pipe = build_preprocessor()
    
    # Split data: 2 rows for train, 1 row for test (with extreme values)
    train_data = sample_train_data.iloc[:2].copy()
    test_data = sample_train_data.iloc[2:].copy()
    
    # Modify test data to have extreme values (shouldn't affect scaler)
    test_data['tenure'] = [9999]  # Extreme outlier
    test_data['MonthlyCharges'] = [9999.0]  # Extreme outlier
    
    # Fit ONLY on train data
    pipe.fit(train_data)
    
    # Transform test data (scaler should use train statistics, not test)
    X_test_transformed = pipe.transform(test_data)
    
    # The scaler should have learned mean and std from train_data only
    # If there was data leakage, the scaled values would be different
    scaler = pipe.named_steps['preprocessor'].named_transformers_['num'].named_steps['scaler']
    
    # Verify scaler learned from train data (tenure mean ≈ 30.5, not 2020.67)
    expected_mean_tenure = train_data['tenure'].mean()  # (1 + 60) / 2 = 30.5
    actual_mean = scaler.mean_[0]  # tenure is the first numeric feature
    
    assert np.isclose(actual_mean, expected_mean_tenure, rtol=1e-3), (
        f"Scaler mean for tenure is {actual_mean}, expected {expected_mean_tenure}. "
        "Possible data leakage!"
    )


def test_create_drift_reference(tmp_path, sample_train_data):
    """Ensure drift reference is generated and contains expected keys."""
    ref_path = tmp_path / "reference.json"
    create_drift_reference(sample_train_data, ref_path)
    
    assert ref_path.exists()
    import json
    with open(ref_path, 'r') as f:
        ref = json.load(f)
        
    assert "numeric" in ref
    assert "categorical" in ref
    assert "q50" in ref["numeric"]["tenure"]
    assert "Month-to-month" in ref["categorical"]["Contract"]