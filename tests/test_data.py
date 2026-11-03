"""
Tests for the DatasetLoader to ensure strict schema validation.
"""
import pytest       # type: ignore
import pandas as pd     # type: ignore
from pathlib import Path    
from churn.data import DatasetLoader  # type: ignore

@pytest.fixture
def valid_csv(tmp_path: Path) -> Path:
    """Creates a minimal valid CSV for testing."""
    data = {
        'customerID': ['1', '2'],
        'gender': ['Male', 'Female'],
        'SeniorCitizen': [0, 1],
        'Partner': ['Yes', 'No'],
        'Dependents': ['No', 'Yes'],
        'tenure': [1, 60],
        'PhoneService': ['No', 'Yes'],
        'MultipleLines': ['No phone service', 'Yes'],
        'InternetService': ['DSL', 'Fiber optic'],
        'OnlineSecurity': ['No', 'Yes'],
        'OnlineBackup': ['Yes', 'No'],
        'DeviceProtection': ['No', 'Yes'],
        'TechSupport': ['No', 'Yes'],
        'StreamingTV': ['No', 'Yes'],
        'StreamingMovies': ['No', 'Yes'],
        'Contract': ['Month-to-month', 'Two year'],
        'PaperlessBilling': ['Yes', 'No'],
        'PaymentMethod': ['Electronic check', 'Mailed check'],
        'MonthlyCharges': [29.85, 84.70],
        'TotalCharges': [29.85, 4887.90],
        'Churn': ['No', 'Yes']
    }
    file_path = tmp_path / "valid.csv"
    pd.DataFrame(data).to_csv(file_path, index=False)
    return file_path

def test_load_valid_data(valid_csv: Path) -> None:
    """Ensure valid data loads without errors."""
    df = DatasetLoader.load(valid_csv)
    assert len(df) == 2
    assert 'Churn' in df.columns

def test_missing_column_fails(tmp_path: Path) -> None:
    """Ensure missing columns raise a ValueError."""
    file_path = tmp_path / "bad.csv"
    pd.DataFrame({'customerID': ['1']}).to_csv(file_path, index=False)
    
    with pytest.raises(ValueError, match="Missing expected columns"):
        DatasetLoader.load(file_path)

def test_invalid_category_fails(valid_csv: Path) -> None:
    """Ensure unknown categories raise a ValueError."""
    df = pd.read_csv(valid_csv)
    df.loc[0, 'gender'] = 'Alien' # Invalid category
    bad_path = valid_csv.parent / "bad_cat.csv"
    df.to_csv(bad_path, index=False)
    
    with pytest.raises(ValueError, match="invalid categories"):
        DatasetLoader.load(bad_path)