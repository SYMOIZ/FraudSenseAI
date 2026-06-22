"""Pydantic request / response models for FraudSenseAI API."""

from pydantic import BaseModel, Field
from typing import Literal


class TransactionRequest(BaseModel):
    """Single transaction feature vector (V1-V28 + Amount)."""
    V1: float = 0.0
    V2: float = 0.0
    V3: float = 0.0
    V4: float = 0.0
    V5: float = 0.0
    V6: float = 0.0
    V7: float = 0.0
    V8: float = 0.0
    V9: float = 0.0
    V10: float = 0.0
    V11: float = 0.0
    V12: float = 0.0
    V13: float = 0.0
    V14: float = 0.0
    V15: float = 0.0
    V16: float = 0.0
    V17: float = 0.0
    V18: float = 0.0
    V19: float = 0.0
    V20: float = 0.0
    V21: float = 0.0
    V22: float = 0.0
    V23: float = 0.0
    V24: float = 0.0
    V25: float = 0.0
    V26: float = 0.0
    V27: float = 0.0
    V28: float = 0.0
    Amount: float = Field(default=0.0, ge=0.0, description="Transaction amount in USD")

    def to_list(self) -> list:
        return [getattr(self, f"V{i}") for i in range(1, 29)] + [self.Amount]


class PredictionResponse(BaseModel):
    fraud_probability: float
    risk_score: float
    risk_level: Literal["Low", "Medium", "High"]
    is_fraud: bool
    model_used: str
    threshold: float


class BatchPredictionResponse(BaseModel):
    results: list[PredictionResponse]
    total: int
    fraud_count: int
    fraud_rate: float


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    version: str


class MetricsResponse(BaseModel):
    lstm_metrics: dict
    rf_metrics: dict
    dataset_stats: dict
    lstm_threshold: float
    rf_threshold: float
