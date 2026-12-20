"""
FastAPI Application for Churn Prediction with Prometheus Metrics.
"""
import time
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import PlainTextResponse
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST

from .schemas import ChurnInput, ChurnResponse
from .service import model_service
from ..metrics import PREDICTION_REQUESTS, PREDICTION_LATENCY

app = FastAPI(
    title="Telco Churn Prediction API",
    description="Service de IA em Produção (Tema 10)",
    version="1.0.0"
)

@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": model_service.pipeline is not None}

@app.get("/metrics")
def metrics():
    """Endpoint for Prometheus to scrape metrics."""
    return PlainTextResponse(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )

@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    """Middleware to record latency and count requests/errors."""
    start_time = time.time()

     # Ignora os scrapes do Prometheus — só conta pedidos de negócio
    if request.url.path == "/metrics":
        return await call_next(request)
    
    response = await call_next(request)
    
    duration = time.time() - start_time
    PREDICTION_LATENCY.observe(duration)
    
    # Count requests by status code
    status = "success" if response.status_code < 400 else "error"
    PREDICTION_REQUESTS.labels(status=status).inc()
    
    return response

@app.post("/predict", response_model=ChurnResponse)
def predict_churn(input_data: ChurnInput):
    """
    Predicts churn probability for a customer.
    Returns 422 if input is invalid (handled automatically by Pydantic).
    """
    try:
        data_dict = input_data.model_dump()
        result = model_service.predict(data_dict)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))