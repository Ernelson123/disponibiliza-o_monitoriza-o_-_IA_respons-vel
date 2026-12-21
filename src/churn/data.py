"""
Data loading and validation module.
Ensures that the raw data matches the expected schema before any processing.
This prevents silent failures and ensures data quality from the start.
"""
import pandas as pd     # type: ignore
from pathlib import Path
from typing import List, Dict, Any

class DatasetLoader:
    """
    Loads and validates the Telco Customer Churn dataset.
    Prevents silent failures by enforcing strict schema checks.
    """
    
    # Expected columns for the standard 21-column dataset (no data leakage columns)
    EXPECTED_COLUMNS = [
        'customerID', 'gender', 'SeniorCitizen', 'Partner', 'Dependents',
        'tenure', 'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity',
        'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
        'Contract', 'PaperlessBilling', 'PaymentMethod', 'MonthlyCharges', 'TotalCharges', 'Churn'
    ]
    
    # Allowed values for key categorical columns to catch typos or new categories early
    ALLOWED_CATEGORIES: Dict[str, List[Any]] = {
        'gender': ['Male', 'Female'],
        'SeniorCitizen': [0, 1],
        'Churn': ['Yes', 'No'],
        'Contract': ['Month-to-month', 'One year', 'Two year']
    }

    @classmethod
    def load(cls, file_path: Path) -> pd.DataFrame:
        """
        Loads the CSV file, cleans known IBM dataset issues, and validates schema.
        
        Args:
            file_path: Path to the CSV file.
            
        Returns:
            pd.DataFrame: The validated and cleaned dataframe.
            
        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the data does not match the expected schema.
        """
        if not file_path.exists():
            raise FileNotFoundError(f"Dataset not found at {file_path}")
        
        df = pd.read_csv(file_path)
        
        # Clean known IBM Telco Churn dataset issues BEFORE validation
        cls._clean_ibm_dataset_issues(df)
        
        cls._validate_schema(df)
        return df

    @classmethod
    def _clean_ibm_dataset_issues(cls, df: pd.DataFrame) -> None:
        """
        Fixes known issues in the IBM Telco Churn dataset:
        1. TotalCharges has spaces (" ") for tenure=0 customers
        2. SeniorCitizen may be loaded as string instead of int
        """
        # Fix 1: TotalCharges - replace spaces/empty with 0, convert to numeric
        if 'TotalCharges' in df.columns:
            df['TotalCharges'] = (
                df['TotalCharges']
                .replace(' ', '0')
                .replace('', '0')
            )
            df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
            df['TotalCharges'] = df['TotalCharges'].fillna(0.0)
            
            # Validate no negative values after cleaning
            negative_mask = df['TotalCharges'] < 0
            if negative_mask.any():
                raise ValueError(
                    f"TotalCharges contains {negative_mask.sum()} negative values after cleaning"
                )
        
        # Fix 2: SeniorCitizen - ensure it's integer type
        if 'SeniorCitizen' in df.columns:
            df['SeniorCitizen'] = pd.to_numeric(
                df['SeniorCitizen'], errors='coerce'
            ).fillna(0).astype(int)

    @classmethod
    def _validate_schema(cls, df: pd.DataFrame) -> None:
        """
        Checks for missing columns, empty dataframe, and invalid categories.
        """
        # 1. Check for missing columns
        missing_cols = set(cls.EXPECTED_COLUMNS) - set(df.columns)
        if missing_cols:
            raise ValueError(f"Missing expected columns: {missing_cols}")
        
        # 2. Check for empty dataframe
        if df.empty:
            raise ValueError("The dataset is empty.")
        
        # 3. Check specific categorical values
        for col, allowed in cls.ALLOWED_CATEGORIES.items():
            if col in df.columns:
                # Drop NaNs for validation, as we handle missing values separately in preprocessing
                unique_vals = df[col].dropna().unique()
                
                # Convert numpy array to list to satisfy strict type checkers (mypy)
                # while maintaining runtime correctness.
                invalid_vals = set(unique_vals.tolist()) - set(allowed)  # type: ignore[arg-type]
                if invalid_vals:
                    raise ValueError(f"Column '{col}' contains invalid categories: {invalid_vals}")