"""Data preprocessing, normalization, and LSTM sequence generation."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
import joblib
import os


class FraudPreprocessor:
    def __init__(self, sequence_length: int = 5, random_seed: int = 42):
        self.sequence_length = sequence_length
        self.random_seed = random_seed
        self.scaler = StandardScaler()
        self.feature_cols: list[str] = []

    def load_dataset(self, path: str) -> pd.DataFrame:
        print(f"  Loading dataset from: {path}")
        df = pd.read_csv(path)
        print(f"  Shape: {df.shape}  |  Fraud rate: {df['Class'].mean():.4%}")
        return df

    def explore(self, df: pd.DataFrame) -> None:
        print("\n── Dataset Preview ──────────────────────────────────────────")
        print(df.head(3).to_string())
        print(f"\nShape          : {df.shape}")
        print(f"Missing values : {df.isnull().sum().sum()}")
        print(f"Legit txns     : {(df['Class'] == 0).sum():,}")
        print(f"Fraud txns     : {(df['Class'] == 1).sum():,}")
        print(f"Fraud ratio    : {df['Class'].mean():.4%}")

    def preprocess(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Normalize features, handle missing values, return X and y."""
        df = df.copy()

        # Drop duplicates
        df.drop_duplicates(inplace=True)

        # Fill missing values with column median
        df.fillna(df.median(numeric_only=True), inplace=True)

        # Feature columns: V1-V28 + Amount (Time dropped — not predictive)
        self.feature_cols = [c for c in df.columns if c.startswith("V")] + ["Amount"]

        X = df[self.feature_cols].values
        y = df["Class"].values

        # StandardScaler: V features already PCA-transformed; Amount needs scaling
        X = self.scaler.fit_transform(X)
        print(f"  Scaled {len(self.feature_cols)} features with StandardScaler")
        return X, y

    def apply_smote(self, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Oversample minority class with SMOTE to address class imbalance."""
        print(f"  Before SMOTE — Legit: {(y==0).sum():,}  Fraud: {(y==1).sum():,}")
        smote = SMOTE(random_state=self.random_seed)
        X_res, y_res = smote.fit_resample(X, y)
        print(f"  After  SMOTE — Legit: {(y_res==0).sum():,}  Fraud: {(y_res==1).sum():,}")
        return X_res, y_res

    def build_sequences(self, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Convert flat feature matrix into overlapping windows for LSTM."""
        seq_len = self.sequence_length
        n_samples = len(X) - seq_len
        X_seq = np.array([X[i:i + seq_len] for i in range(n_samples)])
        y_seq = y[seq_len:]  # label = label of the last transaction in each window
        print(f"  Sequences built — shape: {X_seq.shape}  labels: {y_seq.shape}")
        return X_seq, y_seq

    def save_scaler(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.scaler, path)
        print(f"  Scaler saved to {path}")

    def load_scaler(self, path: str) -> None:
        self.scaler = joblib.load(path)
