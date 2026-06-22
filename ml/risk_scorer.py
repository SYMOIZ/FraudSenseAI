"""Fraud risk scoring and risk-level classification."""

import numpy as np
import pandas as pd


def compute_risk_score(proba: np.ndarray) -> np.ndarray:
    """Map fraud probability [0,1] to risk score [0,100]."""
    score = np.where(
        proba < 0.5,
        proba * 60,
        30 + (proba - 0.5) * 140,
    )
    return np.clip(score, 0, 100).round(1)


def classify_risk(risk_score: np.ndarray,
                  low_th: float = 30.0,
                  high_th: float = 70.0) -> np.ndarray:
    return np.where(risk_score <= low_th, "Low",
           np.where(risk_score <= high_th, "Medium", "High"))


def build_prediction_report(proba: np.ndarray, y_true: np.ndarray,
                             threshold: float = 0.5) -> pd.DataFrame:
    scores = compute_risk_score(proba)
    levels = classify_risk(scores)
    preds  = (proba >= threshold).astype(int)
    return pd.DataFrame({
        "fraud_probability": np.round(proba, 4),
        "risk_score":        scores,
        "risk_level":        levels,
        "predicted_fraud":   preds,
        "actual_fraud":      y_true.astype(int),
    })


def score_single(proba: float) -> dict:
    score = float(compute_risk_score(np.array([proba]))[0])
    level = str(classify_risk(np.array([score]))[0])
    return {"fraud_probability": round(proba, 4),
            "risk_score": score,
            "risk_level": level}
