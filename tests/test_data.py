"""
Tests for the DatasetLoader to ensure strict schema validation.
Covers: valid data, missing columns, invalid categories, IBM dataset bugs, and edge cases.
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
    df.loc[0, 'gender'] = 'Alien'  # Invalid category
    bad_path = valid_csv.parent / "bad_cat.csv"
    df.to_csv(bad_path, index=False)
    
    with pytest.raises(ValueError, match="invalid categories"):
        DatasetLoader.load(bad_path)


def test_file_not_found_fails() -> None:
    """Ensure non-existent file raises FileNotFoundError."""
    fake_path = Path("/tmp/nonexistent_file_12345.csv")
    
    with pytest.raises(FileNotFoundError, match="Dataset not found"):
        DatasetLoader.load(fake_path)


def test_empty_dataframe_fails(tmp_path: Path) -> None:
    """Ensure empty dataframe raises ValueError."""
    file_path = tmp_path / "empty.csv"
    # Create CSV with headers but no data
    pd.DataFrame(columns=['customerID', 'gender', 'SeniorCitizen', 'Partner', 
                          'Dependents', 'tenure', 'PhoneService', 'MultipleLines',
                          'InternetService', 'OnlineSecurity', 'OnlineBackup',
                          'DeviceProtection', 'TechSupport', 'StreamingTV',
                          'StreamingMovies', 'Contract', 'PaperlessBilling',
                          'PaymentMethod', 'MonthlyCharges', 'TotalCharges', 'Churn']
                 ).to_csv(file_path, index=False)
    
    with pytest.raises(ValueError, match="empty"):
        DatasetLoader.load(file_path)


def test_totalcharges_blank_space_ibm_bug(tmp_path: Path) -> None:
    """
    Test the known IBM Telco Churn dataset bug:
    Customers with tenure=0 have TotalCharges=" " (blank space).
    This should NOT crash the loader.
    """
    data = {
        'customerID': ['1', '2'],
        'gender': ['Male', 'Female'],
        'SeniorCitizen': [0, 1],
        'Partner': ['Yes', 'No'],
        'Dependents': ['No', 'Yes'],
        'tenure': [0, 60],  # ← tenure=0 triggers the bug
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
        'TotalCharges': [' ', '4887.90'],  # ← Blank space (IBM bug)
        'Churn': ['No', 'Yes']
    }
    file_path = tmp_path / "ibm_bug.csv"
    pd.DataFrame(data).to_csv(file_path, index=False)
    
    # Should NOT crash - the loader/preprocessing should handle this
    df = DatasetLoader.load(file_path)
    assert len(df) == 2
    assert 'TotalCharges' in df.columns


def test_seniorcitizen_as_string(tmp_path: Path) -> None:
    """
    Test that SeniorCitizen loaded as string ("0", "1") is handled correctly.
    pd.read_csv may load it as string depending on the CSV format.
    """
    data = {
        'customerID': ['1', '2'],
        'gender': ['Male', 'Female'],
        'SeniorCitizen': ['0', '1'],  # ← Strings instead of ints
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
    file_path = tmp_path / "string_senior.csv"
    pd.DataFrame(data).to_csv(file_path, index=False)
    
    # Should NOT crash - the loader should handle string-to-int conversion
    df = DatasetLoader.load(file_path)
    assert len(df) == 2