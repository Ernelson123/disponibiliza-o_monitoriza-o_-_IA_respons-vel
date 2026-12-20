"""
Tests for the FastAPI application.
"""
import pytest
from fastapi.testclient import TestClient
from churn.api.main import app

client = TestClient(app)

def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_valid_prediction():
    """Test a valid request returns 200 and correct schema."""
    payload = {
        "gender": "Male", "SeniorCitizen": 0, "Partner": "Yes", "Dependents": "No",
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
    assert data["model_version"] == "v1.0.0"

def test_invalid_input_returns_422():
    """Test that missing fields return 422 Unprocessable Entity."""
    payload = {"gender": "Male"} # Missing 19 fields
    response = client.post("/predict", json=payload)
    assert response.status_code == 422