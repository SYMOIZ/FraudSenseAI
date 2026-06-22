"""FraudSenseAI FastAPI Backend

Endpoints:
  GET  /health         - health check
  GET  /metrics        - model performance metrics
  POST /predict        - single transaction prediction (Random Forest, fast)
  POST /risk-score     - single transaction risk score
  POST /batch-predict  - batch predictions
"""

import os, sys, json, logging
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from api.models import (TransactionRequest, PredictionResponse,
                        BatchPredictionResponse, HealthResponse, MetricsResponse)
from ml.rf_model import RandomForestFraudDetector
from ml.preprocessor import FraudPreprocessor
from ml.risk_scorer import compute_risk_score, classify_risk

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("fraudsense")

RF_PATH     = os.getenv("RF_MODEL_PATH",    "outputs/rf_model.pkl")
SCALER_PATH = os.getenv("SCALER_SAVE_PATH", "outputs/scaler.pkl")
META_PATH   = os.getenv("META_PATH",        "outputs/model_meta.json")
VERSION     = "1.0.0"

_rf: RandomForestFraudDetector = None
_pre: FraudPreprocessor = None
_meta: dict = {}


def _load_models():
    global _rf, _pre, _meta
    if not os.path.exists(RF_PATH):
        logger.warning("RF model not found at %s - run training/train.py first", RF_PATH)
        return False
    _rf = RandomForestFraudDetector()
    _rf.load(RF_PATH)
    _pre = FraudPreprocessor()
    _pre.load_scaler(SCALER_PATH)
    if os.path.exists(META_PATH):
        with open(META_PATH) as f:
            _meta = json.load(f)
    logger.info("Models loaded. RF threshold=%.3f", _rf.threshold)
    return True


@asynccontextmanager
async def lifespan(app: FastAPI):
    _load_models()
    yield


app = FastAPI(
    title="FraudSenseAI API",
    description="Intelligent Financial Fraud Detection - DWDM Final Project",
    version=VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _require_models():
    if _rf is None:
        raise HTTPException(503, "Models not loaded. Run: python training/train.py")


def _predict_single(txn: TransactionRequest) -> PredictionResponse:
    features = np.array([txn.to_list()])
    scaled = _pre.scaler.transform(features)
    proba = float(_rf.predict_proba(scaled)[0])
    score = float(compute_risk_score(np.array([proba]))[0])
    level = str(classify_risk(np.array([score]))[0])
    return PredictionResponse(
        fraud_probability=round(proba, 4),
        risk_score=score,
        risk_level=level,
        is_fraud=proba >= _rf.threshold,
        model_used="RandomForest",
        threshold=_rf.threshold,
    )


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="healthy",
        models_loaded=_rf is not None,
        version=VERSION,
    )


@app.get("/metrics", response_model=MetricsResponse)
def metrics():
    _require_models()
    return MetricsResponse(
        lstm_metrics=_meta.get("lstm_metrics", {}),
        rf_metrics=_meta.get("rf_metrics", {}),
        dataset_stats=_meta.get("dataset_stats", {}),
        lstm_threshold=_meta.get("lstm_threshold", 0.5),
        rf_threshold=_rf.threshold,
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(txn: TransactionRequest):
    _require_models()
    return _predict_single(txn)


@app.post("/risk-score", response_model=PredictionResponse)
def risk_score(txn: TransactionRequest):
    _require_models()
    return _predict_single(txn)


@app.post("/batch-predict", response_model=BatchPredictionResponse)
def batch_predict(transactions: list[TransactionRequest]):
    _require_models()
    if len(transactions) > 1000:
        raise HTTPException(400, "Batch size limited to 1000 transactions")
    results = [_predict_single(t) for t in transactions]
    fraud_count = sum(1 for r in results if r.is_fraud)
    return BatchPredictionResponse(
        results=results,
        total=len(results),
        fraud_count=fraud_count,
        fraud_rate=round(fraud_count / len(results), 4),
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
