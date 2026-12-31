"""
Pydantic schemas for API input validation.
FAIRNESS: gender and SeniorCitizen are NOT accepted (extra='forbid').
TotalCharges is numeric; non-numeric / NaN / blank values are rejected (422).
"""
from pydantic import BaseModel, ConfigDict, Field
from typing import Literal, List


class ChurnInput(BaseModel):
    """Input schema for churn prediction."""

    # Reject extra fields (e.g. gender) and NaN/inf ("nan", "inf", " ").
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    # Numeric features
    tenure: int = Field(..., ge=0, le=120, description="Months as customer")
    MonthlyCharges: float = Field(..., ge=0, le=1000, description="Monthly charges in EUR")
    TotalCharges: float = Field(..., ge=0, le=100000, description="Total charges in EUR")

    # Categorical features
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]
    PaymentMethod: Literal[
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"
    ]


class ChurnResponse(BaseModel):
    """Response schema for churn prediction."""
    churn_probability: float = Field(..., description="Probability of churn (0.0 to 1.0)")
    predicted_class: str = Field(..., description="'churn' or 'no_churn'")
    model_version: str = Field(..., description="Model version identifier")
    top_factors: List[str] = Field(..., description="Top 3 contributing factors")