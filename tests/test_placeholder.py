"""
Placeholder test to verify the testing environment and package installation.
"""
import sys
import pytest

def test_python_version():
    """Ensure we are running on Python 3.13+ as required."""
    assert sys.version_info >= (3, 13), "Python 3.13 or higher is required"

def test_import_churn():
    """Ensure the local package is installed in editable mode."""
    import churn
    assert churn is not None

def test_critical_dependencies():
    """Ensure critical dependencies are installed."""
    import fastapi
    import pydantic
    import sklearn
    import skops
    import pandas
    import numpy
    import prometheus_client
    
    # Verify minimum versions (optional but good practice)
    assert pydantic.__version__.startswith("2."), "Pydantic v2 required"

def test_model_file_exists():
    """Ensure the trained model exists (skip if not trained yet)."""
    from pathlib import Path
    from churn.config import MODELS_DIR
    
    model_path = MODELS_DIR / "best_model_LogisticRegression.skops"
    if not model_path.exists():
        pytest.skip("Model not trained yet — run scripts/train.py first")
    assert model_path.exists()

def test_drift_reference_exists():
    """Ensure the drift reference file exists (skip if not generated yet)."""
    from pathlib import Path
    from churn.config import DATA_DIR
    
    ref_path = DATA_DIR / "drift_reference.json"
    if not ref_path.exists():
        pytest.skip("Drift reference not generated yet — run scripts/train.py first")
    assert ref_path.exists()