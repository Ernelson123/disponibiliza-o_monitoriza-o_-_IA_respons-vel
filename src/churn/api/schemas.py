"""
Pydantic schemas for the Churn Prediction API.
Defines the strict contract for requests and responses.
"""
from pydantic import BaseModel, Field, ConfigDict, field_validator
from typing import List

class ChurnInput(BaseModel):
    """
    Input schema matching the 20 features required by the model.
    Note: customerID and Churn are excluded to prevent data leakage.
    """
    model_config = ConfigDict(
        extra='forbid',  # Rejeitar campos não definidos (segurança)
        str_strip_whitespace=True,  # Limpar espaços automaticamente
    )
    
    gender: str = Field(..., description="Male or Female")
    SeniorCitizen: int = Field(..., ge=0, le=1, description="0 or 1")
    Partner: str = Field(..., description="Yes or No")
    Dependents: str = Field(..., description="Yes or No")
    tenure: int = Field(..., ge=0, description="Months as customer (0-100)")
    PhoneService: str = Field(..., description="Yes or No")
    MultipleLines: str = Field(..., description="Yes, No, or No phone service")
    InternetService: str = Field(..., description="DSL, Fiber optic, or No")
    OnlineSecurity: str = Field(..., description="Yes, No, or No internet service")
    OnlineBackup: str = Field(..., description="Yes, No, or No internet service")
    DeviceProtection: str = Field(..., description="Yes, No, or No internet service")
    TechSupport: str = Field(..., description="Yes, No, or No internet service")
    StreamingTV: str = Field(..., description="Yes, No, or No internet service")
    StreamingMovies: str = Field(..., description="Yes, No, or No internet service")
    Contract: str = Field(..., description="Month-to-month, One year, or Two year")
    PaperlessBilling: str = Field(..., description="Yes or No")
    PaymentMethod: str = Field(..., description="Electronic check, Mailed check, Bank transfer, or Credit card")
    MonthlyCharges: float = Field(..., ge=0, le=500, description="Monthly charges in euros")
    TotalCharges: str = Field(..., description="Total charges (string to handle empty values in raw data)")
    
    @field_validator('TotalCharges')
    @classmethod
    def validate_total_charges(cls, v):
        """Converter espaços em branco ou valores vazios para '0.0'."""
        if isinstance(v, str) and v.strip() == '':
            return '0.0'
        return str(v)

class ChurnResponse(BaseModel):
    """
    Output schema with churn probability, predicted class, and explainability.
    """
    churn_probability: float = Field(..., description="Probability of churn (0.0 to 1.0)")
    predicted_class: str = Field(..., description="churn or no_churn")
    model_version: str = Field(..., description="Version of the model used")
    top_factors: List[str] = Field(
        ..., 
        description="Top 3 features contributing to this prediction (SHAP-equivalent via LR coefficients)"
    )