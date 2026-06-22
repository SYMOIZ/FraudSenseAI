"""Data preprocessing, normalization, and LSTM sequence generation."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import joblib
import os


class FraudPreprocessor:
    def __init__(self, sequence_length: int = 5, random_seed: int = 42):
        self.sequence_length = sequence_length
        self.random_seed = random_seed
        self.scaler = StandardScaler()
        self.feature_cols: list = []
        self.optimal_threshold: float = 0.5

    def load_dataset(self, path: str) -> pd.DataFrame:
        print(f"  Loading: {path}")
        df = pd.read_csv(path)
        print(f"  Shape: {df.shape}  |  Fraud rate: {df['Class'].mean():.4%}")
        return df

    def explore(self, df: pd.DataFrame) -> dict:
        info = {
            "shape": df.shape,
            "missing": int(df.isnull().sum().sum()),
            "n_legit": int((df["Class"] == 0).sum()),
            "n_fraud": int((df["Class"] == 1).sum()),
            "fraud_rate": float(df["Class"].mean()),
        }
        print(f"\n  Shape          : {info['shape']}")
        print(f"  Missing values : {info['missing']}")
        print(f"  Legit txns     : {info['n_legit']:,}")
        print(f"  Fraud txns     : {info['n_fraud']:,}")
        print(f"  Fraud ratio    : {info['fraud_rate']:.4%}")
        return info

    def preprocess(self, df: pd.DataFrame) -> tuple:
        df = df.copy().drop_duplicates()
        df.fillna(df.median(numeric_only=True), inplace=True)
        self.feature_cols = [c for c in df.columns if c.startswith("V")] + ["Amount"]
        X = self.scaler.fit_transform(df[self.feature_cols].values)
        y = df["Class"].values
        print(f"  Scaled {len(self.feature_cols)} features")
        return X, y

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        df = df.copy()
        df.fillna(df.median(numeric_only=True), inplace=True)
        return self.scaler.transform(df[self.feature_cols].values)

    def apply_smote(self, X: np.ndarray, y: np.ndarray) -> tuple:
        n_fraud = (y == 1).sum()
        print(f"  Before SMOTE - Legit: {(y==0).sum():,}  Fraud: {n_fraud:,}")
        smote = SMOTE(random_state=self.random_seed)
        X_res, y_res = smote.fit_resample(X, y)
        print(f"  After  SMOTE - Legit: {(y_res==0).sum():,}  Fraud: {(y_res==1).sum():,}")
        return X_res, y_res

    def build_sequences(self, X: np.ndarray, y: np.ndarray) -> tuple:
        seq_len = self.sequence_length
        n = len(X) - seq_len
        X_seq = np.stack([X[i:i + seq_len] for i in range(n)])
        y_seq = y[seq_len:]
        print(f"  Sequences: {X_seq.shape}  labels: {y_seq.shape}")
        return X_seq, y_seq

    def save_scaler(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        joblib.dump({"scaler": self.scaler, "feature_cols": self.feature_cols}, path)

    def load_scaler(self, path: str) -> None:
        data = joblib.load(path)
        self.scaler = data["scaler"]
        self.feature_cols = data["feature_cols"]
