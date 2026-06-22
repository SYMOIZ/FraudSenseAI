"""Risk scoring and classification from raw model probabilities."""

import numpy as np
import pandas as pd


LOW_THRESHOLD  = 0.30
HIGH_THRESHOLD = 0.70


def compute_risk_score(proba: np.ndarray) -> np.ndarray:
    """Map raw probability to a 0-100 risk score with amplification near extremes."""
    score = np.where(
        proba < 0.5,
        proba * 60,                      # 0-30 range for low probability
        30 + (proba - 0.5) * 140         # 30-100 range for high probability
    )
    return np.clip(score, 0, 100).round(1)


def classify_risk(risk_score: np.ndarray,
                  low_th: float = LOW_THRESHOLD,
                  high_th: float = HIGH_THRESHOLD) -> np.ndarray:
    """Classify risk as Low / Medium / High based on probability thresholds."""
    conditions = [
        risk_score <= low_th * 100,
        risk_score <= high_th * 100,
    ]
    choices = ["Low", "Medium"]
    return np.select(conditions, choices, default="High")


def build_prediction_report(proba: np.ndarray, y_true: np.ndarray) -> pd.DataFrame:
    risk_scores  = compute_risk_score(proba)
    risk_levels  = classify_risk(risk_scores)
    predictions  = (proba >= 0.5).astype(int)

    df = pd.DataFrame({
        "fraud_probability": np.round(proba, 4),
        "risk_score":        risk_scores,
        "risk_level":        risk_levels,
        "predicted_fraud":   predictions,
        "actual_fraud":      y_true.astype(int),
    })
    return df
