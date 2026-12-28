"""
FastAPI Application for Churn Prediction with Prometheus Metrics.
Security: internal errors are logged server-side; clients receive a generic message.
"""
import time
import logging
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import PlainTextResponse
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST

from .schemas import ChurnInput, ChurnResponse
from .service import model_service
from ..metrics import PREDICTION_REQUESTS, PREDICTION_LATENCY

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Telco Churn Prediction API",
    description="Serviço de IA em Produção (Tema 10) — Previsão de Churn com MLOps e IA Responsável",
    version="1.0.0"
)


@app.get("/health")
async def health_check():
    """Health check endpoint — usado pelo Docker e orquestradores."""
    return {"status": "healthy", "model_loaded": model_service.pipeline is not None}


@app.get("/metrics")
def metrics():
    """Endpoint for Prometheus to scrape metrics."""
    return PlainTextResponse(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    """Record latency and count requests/errors; skip infrastructure endpoints."""
    start_time = time.time()
    if request.url.path in ["/metrics", "/health", "/docs", "/openapi.json", "/favicon.ico"]:
        return await call_next(request)

    response = await call_next(request)
    duration = time.time() - start_time
    PREDICTION_LATENCY.observe(duration)
    status = "success" if response.status_code < 400 else "error"
    PREDICTION_REQUESTS.labels(status=status, endpoint=request.url.path).inc()
    return response


@app.post("/predict", response_model=ChurnResponse)
async def predict_churn(input_data: ChurnInput, request: Request):
    """
    Predicts churn probability for a customer.
    422 for invalid input (Pydantic). 500 returns a generic message; details stay in logs.
    """
    start = time.time()
    try:
        data_dict = input_data.model_dump()
        result = model_service.predict(data_dict)
        logger.info(
            f"Prediction | tenure={data_dict.get('tenure')} | "
            f"prob={result['churn_probability']:.4f} | "
            f"class={result['predicted_class']} | "
            f"time={time.time()-start:.3f}s"
        )
        return result
    except Exception:
        # Log full detail server-side only; never expose internals to the client.
        logger.exception("Prediction failed")
        raise HTTPException(
            status_code=500,
            detail="Internal prediction error. Please retry or contact support.",
        )