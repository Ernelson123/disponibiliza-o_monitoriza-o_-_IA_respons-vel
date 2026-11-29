"""
FastAPI Application for Churn Prediction.
"""
from fastapi import FastAPI, HTTPException
from .schemas import ChurnInput, ChurnResponse
from .service import model_service

app = FastAPI(
    title="Telco Churn Prediction API",
    description="Service de IA em Produção (Tema 10)",
    version="1.0.0"
)

@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": model_service.pipeline is not None}

@app.post("/predict", response_model=ChurnResponse)
def predict_churn(input_data: ChurnInput):
    """
    Predicts churn probability for a customer.
    Returns 422 if input is invalid (handled automatically by Pydantic).
    """
    try:
        # Convert Pydantic model to dict
        data_dict = input_data.model_dump()
        
        # Run prediction
        result = model_service.predict(data_dict)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))