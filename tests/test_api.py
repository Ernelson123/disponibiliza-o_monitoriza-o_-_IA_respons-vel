"""
Tests for the FastAPI application.
Covers: API health, prediction, validation, outlier detection, and robustness.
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
    
    # Verify schema
    assert "churn_probability" in data
    assert "predicted_class" in data
    assert "model_version" in data
    assert "top_factors" in data  # ✅ NOVO: Verifica explicabilidade
    
    # Verify types
    assert isinstance(data["churn_probability"], float)
    assert data["predicted_class"] in ["churn", "no_churn"]
    assert data["model_version"] == "v1.0.0"
    assert isinstance(data["top_factors"], list)
    assert len(data["top_factors"]) == 3  # ✅ NOVO: Top 3 factors


def test_invalid_input_returns_422():
    """Test that missing fields return 422 Unprocessable Entity."""
    payload = {"gender": "Male"}  # Missing 19 fields
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_outlier_detection_tenure_9999():
    """Test that extreme values (tenure=9999) are handled without crashing."""
    payload = {
        "gender": "Male", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
        "tenure": 9999,  # ← Outlier extremo
        "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
        "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 89.90, "TotalCharges": "89.90"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200  # ✅ Não deve crashar
    data = response.json()
    assert isinstance(data["churn_probability"], float)  # ✅ Outlier → probabilidade muito baixa


def test_unknown_category_robustness():
    """Test that unknown categories don't crash the API (handle_unknown='ignore')."""
    payload = {
        "gender": "Male", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
        "tenure": 10, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "5G_Future",  # ← Categoria desconhecida
        "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No",
        "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
        "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 50.0, "TotalCharges": "50.0"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200  # ✅ Não deve crashar


def test_totalcharges_blank_space():
    """Test that TotalCharges with blank space (IBM dataset bug) is handled."""
    payload = {
        "gender": "Male", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
        "tenure": 0,  # ← tenure=0 → TotalCharges=" " no dataset IBM
        "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No",
        "StreamingMovies": "No", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 29.85,
        "TotalCharges": " "  # ← Espaço em branco (bug conhecido do dataset IBM)
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200  # ✅ Não deve crashar


def test_business_threshold_0_25():
    """Test that the business threshold (0.25) is applied, not the default 0.5."""
    # Cliente com probabilidade entre 0.25 e 0.5 deve ser classificado como "churn"
    payload = {
        "gender": "Male", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No",
        "tenure": 1, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
        "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 89.90, "TotalCharges": "89.90"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    
    # Se probabilidade > 0.25, deve ser "churn"
    if data["churn_probability"] >= 0.25:
        assert data["predicted_class"] == "churn"
    else:
        assert data["predicted_class"] == "no_churn"