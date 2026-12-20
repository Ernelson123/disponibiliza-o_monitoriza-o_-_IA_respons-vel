"""
Pydantic schemas for the Churn Prediction API.
Defines the strict contract for requests and responses.
"""
from pydantic import BaseModel, Field
from typing import List, Optional

class ChurnInput(BaseModel):
    """
    Input schema matching the 20 features required by the model.
    Note: customerID and Churn are excluded.
    """
    gender: str = Field(..., description="Male or Female")
    SeniorCitizen: int = Field(..., description="0 or 1")
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: str = Field(..., description="String because raw data has spaces")

class ChurnResponse(BaseModel):
    """
    Output schema matching the Slide 5 contract.
    """
    churn_probability: float
    predicted_class: str
    model_version: str
    # Note: Real SHAP integration comes in Phase 13. 
    # For Phase 9, we return the top factors based on LR coefficients or a placeholder.
    top_factors: List[str] 