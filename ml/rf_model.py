"""Random Forest baseline for comparison with LSTM."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score)
from sklearn.metrics import precision_recall_curve
import joblib, os


class RandomForestFraudDetector:
    def __init__(self, n_estimators: int = 200, random_seed: int = 42):
        self.clf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=12,
            min_samples_leaf=2,
            class_weight="balanced",
            n_jobs=-1,
            random_state=random_seed,
        )
        self.threshold: float = 0.5

    def train(self, X: np.ndarray, y: np.ndarray) -> None:
        print(f"  Training RF on {X.shape[0]:,} samples ...")
        self.clf.fit(X, y)
        # Optimize threshold
        proba = self.clf.predict_proba(X)[:, 1]
        if len(np.unique(y)) >= 2:
            precisions, recalls, thresholds = precision_recall_curve(y, proba)
            f1s = 2 * precisions * recalls / (precisions + recalls + 1e-9)
            best = np.argmax(f1s[:-1])
            self.threshold = float(thresholds[best])
        print(f"  Done. Threshold: {self.threshold:.3f}")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(X)[:, 1]

    def predict(self, X: np.ndarray, threshold: float = None) -> np.ndarray:
        th = threshold if threshold is not None else self.threshold
        return (self.predict_proba(X) >= th).astype(int)

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        proba = self.predict_proba(X)
        preds = self.predict(X)
        return {
            "accuracy":  float(accuracy_score(y, preds)),
            "precision": float(precision_score(y, preds, zero_division=0)),
            "recall":    float(recall_score(y, preds, zero_division=0)),
            "f1":        float(f1_score(y, preds, zero_division=0)),
            "roc_auc":   float(roc_auc_score(y, proba)) if len(np.unique(y)) > 1 else 0.0,
        }

    def feature_importances(self) -> np.ndarray:
        return self.clf.feature_importances_

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        joblib.dump({"clf": self.clf, "threshold": self.threshold}, path)
        print(f"  RF saved: {path}")

    def load(self, path: str) -> None:
        data = joblib.load(path)
        self.clf = data["clf"]
        self.threshold = data.get("threshold", 0.5)
