"""
Tests for the FastAPI application.
Covers: health, prediction, strict validation, outliers, threshold, robustness.
"""
import pytest
from fastapi.testclient import TestClient
from churn.api.main import app

client = TestClient(app)


def _base_payload(**overrides):
    p = {
        "Partner": "No", "Dependents": "No", "tenure": 10,
        "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "DSL",
        "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No",
        "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
        "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 50.0,
        "TotalCharges": 50.0,
    }
    p.update(overrides)
    return p


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True


def test_valid_prediction():
    payload = _base_payload(tenure=1, PhoneService="No", MultipleLines="No phone service",
                            OnlineBackup="Yes", MonthlyCharges=29.85, TotalCharges=29.85,
                            Partner="Yes")
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data["churn_probability"], float)
    assert data["predicted_class"] in ["churn", "no_churn"]
    assert data["model_version"] == "v1.0.0"
    assert isinstance(data["top_factors"], list)
    assert len(data["top_factors"]) == 3


def test_invalid_input_returns_422():
    response = client.post("/predict", json={"tenure": 1})
    assert response.status_code == 422


def test_outlier_detection_tenure_90():
    response = client.post("/predict", json=_base_payload(tenure=90, InternetService="Fiber optic",
                                                          StreamingTV="Yes", StreamingMovies="Yes",
                                                          MonthlyCharges=89.90, TotalCharges=89.90))
    assert response.status_code == 200
    assert isinstance(response.json()["churn_probability"], float)


def test_rejects_extreme_outlier():
    response = client.post("/predict", json=_base_payload(tenure=9999))
    assert response.status_code == 422


def test_rejects_unknown_category():
    response = client.post("/predict", json=_base_payload(InternetService="5G_Future"))
    assert response.status_code == 422


def test_unknown_category_handled_by_model():
    payload = _base_payload(InternetService="No", OnlineSecurity="No internet service",
                            OnlineBackup="No internet service", DeviceProtection="No internet service",
                            TechSupport="No internet service", StreamingTV="No internet service",
                            StreamingMovies="No internet service")
    response = client.post("/predict", json=payload)
    assert response.status_code == 200


def test_totalcharges_and_extra_field_validation():
    """New customers use TotalCharges=0 (200); non-numeric and extra fields are 422."""
    # new customer: blank TotalCharges in the raw data becomes 0 at the API boundary
    assert client.post("/predict", json=_base_payload(tenure=0, TotalCharges=0.0)).status_code == 200
    # non-numeric TotalCharges rejected
    assert client.post("/predict", json=_base_payload(TotalCharges="abc")).status_code == 422
    # blank / NaN TotalCharges rejected
    assert client.post("/predict", json=_base_payload(TotalCharges=" ")).status_code == 422
    # extra field (gender) forbidden
    assert client.post("/predict", json=_base_payload(gender="Male")).status_code == 422


def test_business_threshold_applied():
    from churn.config import DECISION_THRESHOLD
    payload = _base_payload(tenure=1, InternetService="Fiber optic", StreamingTV="Yes",
                            StreamingMovies="Yes", MonthlyCharges=89.90, TotalCharges=89.90)
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    expected = "churn" if data["churn_probability"] >= DECISION_THRESHOLD else "no_churn"
    assert data["predicted_class"] == expected


def test_rejects_negative_tenure():
    assert client.post("/predict", json=_base_payload(tenure=-5)).status_code == 422


def test_rejects_excessive_monthly_charges():
    assert client.post("/predict", json=_base_payload(MonthlyCharges=99999)).status_code == 422


def test_valid_payment_method():
    for method in ["Electronic check", "Mailed check",
                   "Bank transfer (automatic)", "Credit card (automatic)"]:
        response = client.post("/predict", json=_base_payload(PaymentMethod=method, TotalCharges=500.0))
        assert response.status_code == 200, f"Failed for {method}"