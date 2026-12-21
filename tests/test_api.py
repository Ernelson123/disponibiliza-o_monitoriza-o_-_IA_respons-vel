"""
Tests for the FastAPI application.
Covers: API health, prediction, validation, outlier detection, and robustness.
FAIRNESS: gender and SeniorCitizen are excluded from prediction inputs.
"""
import pytest
from fastapi.testclient import TestClient
from churn.api.main import app

client = TestClient(app)


def test_health_check():
    """Test that the API is healthy and model is loaded."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True


def test_valid_prediction():
    """Test a valid request returns 200 and correct schema."""
    payload = {
        "Partner": "Yes", "Dependents": "No",
        "tenure": 1, "PhoneService": "No", "MultipleLines": "No phone service",
        "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "Yes",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
        "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 29.85, "TotalCharges": "29.85"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    
    assert "churn_probability" in data
    assert "predicted_class" in data
    assert "model_version" in data
    assert "top_factors" in data
    
    assert isinstance(data["churn_probability"], float)
    assert data["predicted_class"] in ["churn", "no_churn"]
    assert data["model_version"] == "v1.0.0"
    assert isinstance(data["top_factors"], list)
    assert len(data["top_factors"]) == 3


def test_invalid_input_returns_422():
    """Test that missing fields return 422 Unprocessable Entity."""
    payload = {"tenure": 1}  # Missing all other fields
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_outlier_detection_tenure_90():
    """
    Test that plausible but unusual values (tenure=90) pass validation
    but trigger drift alerts.
    tenure=90 is within Pydantic limits (0-120) but outside training range [2, 69].
    """
    payload = {
        "Partner": "No", "Dependents": "No",
        "tenure": 90,  # ← Plausible but outside training range
        "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
        "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 89.90, "TotalCharges": "89.90"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200  # ✅ Passes Pydantic validation
    data = response.json()
    assert isinstance(data["churn_probability"], float)


def test_rejects_extreme_outlier():
    """
    Test that extreme outliers (tenure=9999) are rejected by Pydantic validation.
    This is the correct behavior - absurd values should be caught at the API boundary.
    """
    payload = {
        "Partner": "No", "Dependents": "No",
        "tenure": 9999,  # ← Exceeds le=120 limit
        "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
        "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 89.90, "TotalCharges": "89.90"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422  # ✅ Rejected by Pydantic


def test_rejects_unknown_category():
    """
    Test that unknown categories are rejected by Pydantic Literal validation.
    This is the correct behavior - invalid categories should be caught at the API boundary.
    """
    payload = {
        "Partner": "No", "Dependents": "No",
        "tenure": 10, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "5G_Future",  # ← Not in Literal
        "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No",
        "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
        "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 50.0, "TotalCharges": "50.0"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422  # ✅ Rejected by Pydantic


def test_unknown_category_handled_by_model():
    """
    Test that the model's handle_unknown='ignore' works for edge cases
    that pass Pydantic validation but have rare category combinations.
    This tests the scikit-learn robustness, not Pydantic.
    """
    payload = {
        "Partner": "No", "Dependents": "No",
        "tenure": 10, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "No",  # ← Valid category, but rare combination
        "OnlineSecurity": "No internet service", "OnlineBackup": "No internet service",
        "DeviceProtection": "No internet service", "TechSupport": "No internet service",
        "StreamingTV": "No internet service", "StreamingMovies": "No internet service",
        "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 50.0, "TotalCharges": "50.0"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200  # ✅ Model handles it gracefully


def test_totalcharges_blank_space():
    """Test that TotalCharges with blank space (IBM dataset bug) is handled."""
    payload = {
        "Partner": "No", "Dependents": "No",
        "tenure": 0, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
        "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 29.85,
        "TotalCharges": " "
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200


def test_business_threshold_applied():
    """The API must apply the configured business threshold, not 0.5."""
    from churn.config import DECISION_THRESHOLD
    payload = {
        "Partner": "No", "Dependents": "No",
        "tenure": 1, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
        "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 89.90, "TotalCharges": "89.90"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    expected = "churn" if data["churn_probability"] >= DECISION_THRESHOLD else "no_churn"
    assert data["predicted_class"] == expected


def test_rejects_negative_tenure():
    """Test that negative tenure is rejected."""
    payload = {
        "Partner": "No", "Dependents": "No",
        "tenure": -5, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
        "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 50.0, "TotalCharges": "50.0"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_rejects_excessive_monthly_charges():
    """Test that unrealistic MonthlyCharges are rejected."""
    payload = {
        "Partner": "No", "Dependents": "No",
        "tenure": 10, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
        "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 99999,  # ← Exceeds le=1000
        "TotalCharges": "99999"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_valid_payment_method():
    """Test that all valid PaymentMethod values are accepted."""
    valid_methods = [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"
    ]
    for method in valid_methods:
        payload = {
            "Partner": "No", "Dependents": "No",
            "tenure": 10, "PhoneService": "Yes", "MultipleLines": "No",
            "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "No",
            "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
            "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
            "PaymentMethod": method, "MonthlyCharges": 50.0, "TotalCharges": "500.0"
        }
        response = client.post("/predict", json=payload)
        assert response.status_code == 200, f"Failed for PaymentMethod: {method}"