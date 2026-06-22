"""Bidirectional LSTM fraud detector.

Key fix vs naive approach: trained on ORIGINAL imbalanced data using class_weight,
not SMOTE-sequences. This ensures test-time distribution matches training.
Threshold is optimized on a held-out validation set via F1 maximization.
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import f1_score, precision_recall_curve


class LSTMFraudDetector:
    def __init__(self, sequence_length: int = 5, n_features: int = 29,
                 lstm_units: int = 64, dropout: float = 0.3,
                 learning_rate: float = 0.001, random_seed: int = 42):
        tf.random.set_seed(random_seed)
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.lstm_units = lstm_units
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.model = None
        self.history = None
        self.threshold: float = 0.5

    def build(self) -> None:
        inp = keras.Input(shape=(self.sequence_length, self.n_features))
        x = keras.layers.Bidirectional(
            keras.layers.LSTM(self.lstm_units, return_sequences=True)
        )(inp)
        x = keras.layers.Dropout(self.dropout)(x)
        x = keras.layers.Bidirectional(
            keras.layers.LSTM(self.lstm_units // 2)
        )(x)
        x = keras.layers.Dropout(self.dropout)(x)
        x = keras.layers.Dense(32, activation="relu")(x)
        x = keras.layers.BatchNormalization()(x)
        out = keras.layers.Dense(1, activation="sigmoid")(x)

        self.model = keras.Model(inp, out, name="FraudSenseAI_LSTM")
        self.model.compile(
            optimizer=keras.optimizers.Adam(self.learning_rate),
            loss="binary_crossentropy",
            metrics=[
                "accuracy",
                keras.metrics.Precision(name="precision"),
                keras.metrics.Recall(name="recall"),
                keras.metrics.AUC(name="pr_auc", curve="PR"),
            ]
        )
        self.model.summary()

    def train(self, X: np.ndarray, y: np.ndarray,
              X_val: np.ndarray = None, y_val: np.ndarray = None,
              epochs: int = 20, batch_size: int = 256) -> dict:
        n_neg, n_pos = (y == 0).sum(), (y == 1).sum()
        class_weight = {0: 1.0, 1: float(n_neg) / max(float(n_pos), 1)}
        print(f"  Class weight for fraud: {class_weight[1]:.1f}x")

        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_pr_auc", patience=5, restore_best_weights=True, mode="max"
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=0
            ),
            keras.callbacks.ModelCheckpoint(
                "outputs/best_lstm.keras", monitor="val_pr_auc",
                save_best_only=True, mode="max", verbose=0
            ),
        ]

        val_data = (X_val, y_val) if X_val is not None else None
        self.history = self.model.fit(
            X, y,
            epochs=epochs,
            batch_size=batch_size,
            validation_data=val_data,
            validation_split=0.2 if val_data is None else 0.0,
            class_weight=class_weight,
            callbacks=callbacks,
            verbose=1,
        )

        # Optimize threshold on validation set
        val_X = X_val if X_val is not None else X
        val_y = y_val if y_val is not None else y
        self._optimize_threshold(val_X, val_y)
        return self.history.history

    def _optimize_threshold(self, X: np.ndarray, y: np.ndarray) -> None:
        proba = self.model.predict(X, verbose=0).flatten()
        if len(np.unique(y)) < 2:
            return
        precisions, recalls, thresholds = precision_recall_curve(y, proba)
        f1s = 2 * precisions * recalls / (precisions + recalls + 1e-9)
        best_idx = np.argmax(f1s[:-1])
        self.threshold = float(thresholds[best_idx])
        print(f"  Optimal threshold: {self.threshold:.3f}  "
              f"(P={precisions[best_idx]:.3f} R={recalls[best_idx]:.3f} "
              f"F1={f1s[best_idx]:.3f})")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X, verbose=0).flatten()

    def predict(self, X: np.ndarray, threshold: float = None) -> np.ndarray:
        th = threshold if threshold is not None else self.threshold
        return (self.predict_proba(X) >= th).astype(int)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.model.save(path)
        print(f"  Model saved: {path}")

    def load(self, path: str) -> None:
        self.model = keras.models.load_model(path)
