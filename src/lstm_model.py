"""LSTM-based fraud detection model using TensorFlow / Keras."""

import numpy as np
import os
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split


class LSTMFraudDetector:
    """Bidirectional LSTM that classifies transaction sequences as fraud/legit."""

    def __init__(self, sequence_length: int = 5, n_features: int = 29,
                 lstm_units: int = 64, dropout: float = 0.3,
                 learning_rate: float = 0.001, random_seed: int = 42):
        tf.random.set_seed(random_seed)
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.lstm_units = lstm_units
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.model: keras.Model | None = None
        self.history = None

    def build(self) -> None:
        inputs = keras.Input(shape=(self.sequence_length, self.n_features))

        x = keras.layers.Bidirectional(
            keras.layers.LSTM(self.lstm_units, return_sequences=True)
        )(inputs)
        x = keras.layers.Dropout(self.dropout)(x)

        x = keras.layers.Bidirectional(
            keras.layers.LSTM(self.lstm_units // 2)
        )(x)
        x = keras.layers.Dropout(self.dropout)(x)

        x = keras.layers.Dense(32, activation="relu")(x)
        x = keras.layers.BatchNormalization()(x)
        outputs = keras.layers.Dense(1, activation="sigmoid")(x)

        self.model = keras.Model(inputs, outputs, name="FraudSenseAI_LSTM")
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss="binary_crossentropy",
            metrics=["accuracy",
                     keras.metrics.Precision(name="precision"),
                     keras.metrics.Recall(name="recall"),
                     keras.metrics.AUC(name="auc")]
        )
        self.model.summary()

    def train(self, X: np.ndarray, y: np.ndarray,
              epochs: int = 20, batch_size: int = 256,
              validation_split: float = 0.2) -> dict:
        assert self.model is not None, "Call build() first"

        # Class weights to handle remaining imbalance after SMOTE
        n_neg = (y == 0).sum()
        n_pos = (y == 1).sum()
        class_weight = {0: 1.0, 1: n_neg / max(n_pos, 1)}

        callbacks = [
            keras.callbacks.EarlyStopping(monitor="val_auc", patience=5,
                                          restore_best_weights=True, mode="max"),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                              patience=3, min_lr=1e-6)
        ]

        self.history = self.model.fit(
            X, y,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            class_weight=class_weight,
            callbacks=callbacks,
            verbose=1
        )
        return self.history.history

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X, verbose=0).flatten()

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.model.save(path)
        print(f"  LSTM model saved to {path}")

    def load(self, path: str) -> None:
        self.model = keras.models.load_model(path)
