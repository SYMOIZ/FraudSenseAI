"""Random Forest baseline model for comparison with LSTM."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, classification_report)
import joblib
import os


class RandomForestFraudDetector:
    """Random Forest trained on flat (non-sequential) feature vectors."""

    def __init__(self, n_estimators: int = 200, random_seed: int = 42):
        self.clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=12,
            min_samples_leaf=2,
            class_weight="balanced",
            n_jobs=-1,
            random_state=random_seed
        )

    def train(self, X: np.ndarray, y: np.ndarray) -> None:
        print(f"  Training RandomForest on {X.shape[0]:,} samples …")
        self.clf.fit(X, y)
        print("  Done.")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(X)[:, 1]

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)

    def evaluate(self, X: np.ndarray, y: np.ndarray,
                 threshold: float = 0.5) -> dict:
        proba = self.predict_proba(X)
        preds = (proba >= threshold).astype(int)
        return {
            "accuracy":  accuracy_score(y, preds),
            "precision": precision_score(y, preds, zero_division=0),
            "recall":    recall_score(y, preds, zero_division=0),
            "f1":        f1_score(y, preds, zero_division=0),
            "roc_auc":   roc_auc_score(y, proba),
        }

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.clf, path)
        print(f"  RF model saved to {path}")

    def load(self, path: str) -> None:
        self.clf = joblib.load(path)
