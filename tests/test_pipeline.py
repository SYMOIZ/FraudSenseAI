"""Unit tests for FraudSenseAI ML pipeline."""

import os, sys
import numpy as np
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ml.data_generator import generate_synthetic_fraud_dataset
from ml.preprocessor   import FraudPreprocessor
from ml.risk_scorer    import compute_risk_score, classify_risk, build_prediction_report
from ml.rf_model       import RandomForestFraudDetector


def test_data_generator_shape():
    df = generate_synthetic_fraud_dataset(n_samples=1000, random_seed=0)
    assert len(df) == 1000
    assert set(["Class", "Amount", "V1", "V28"]).issubset(df.columns)
    assert df["Class"].isin([0, 1]).all()
    assert df.isnull().sum().sum() == 0


def test_data_generator_fraud_presence():
    df = generate_synthetic_fraud_dataset(n_samples=1000, fraud_ratio=0.05, random_seed=1)
    assert df["Class"].sum() > 0


def test_preprocessor_output_shape():
    df = generate_synthetic_fraud_dataset(n_samples=500, random_seed=2)
    pre = FraudPreprocessor(sequence_length=3)
    X, y = pre.preprocess(df)
    assert X.shape == (len(df), 29)  # 28 V features + Amount
    assert y.shape == (len(df),)


def test_scaler_transform_consistency(tmp_path):
    df = generate_synthetic_fraud_dataset(n_samples=200, random_seed=3)
    pre = FraudPreprocessor()
    X, y = pre.preprocess(df)
    path = str(tmp_path / "scaler.pkl")
    pre.save_scaler(path)
    pre2 = FraudPreprocessor()
    pre2.load_scaler(path)
    X2 = pre2.scaler.transform(df[pre2.feature_cols].values)
    np.testing.assert_allclose(X, X2, rtol=1e-5)


def test_sequence_builder():
    pre = FraudPreprocessor(sequence_length=5)
    X = np.random.randn(100, 29)
    y = np.random.randint(0, 2, 100)
    X_seq, y_seq = pre.build_sequences(X, y)
    assert X_seq.shape == (95, 5, 29)
    assert y_seq.shape == (95,)
    np.testing.assert_array_equal(y_seq, y[5:])


def test_smote_increases_minority():
    df = generate_synthetic_fraud_dataset(n_samples=2000, fraud_ratio=0.01, random_seed=4)
    pre = FraudPreprocessor()
    X, y = pre.preprocess(df)
    n_fraud_before = (y == 1).sum()
    X_sm, y_sm = pre.apply_smote(X, y)
    assert (y_sm == 1).sum() >= n_fraud_before


def test_risk_score_range():
    proba = np.array([0.0, 0.1, 0.5, 0.9, 1.0])
    scores = compute_risk_score(proba)
    assert (scores >= 0).all() and (scores <= 100).all()


def test_risk_classification():
    scores = np.array([0, 29, 30, 50, 70, 71, 100])
    levels = classify_risk(scores)
    assert levels[0] == "Low"
    assert levels[3] == "Medium"
    assert levels[6] == "High"


def test_prediction_report():
    proba = np.random.rand(50)
    y_true = np.random.randint(0, 2, 50)
    report = build_prediction_report(proba, y_true)
    assert len(report) == 50
    assert set(report.columns) >= {"fraud_probability", "risk_score", "risk_level",
                                   "predicted_fraud", "actual_fraud"}
    assert report["risk_level"].isin(["Low", "Medium", "High"]).all()


def test_random_forest_train_predict():
    df = generate_synthetic_fraud_dataset(n_samples=2000, random_seed=5)
    pre = FraudPreprocessor()
    X, y = pre.preprocess(df)
    rf = RandomForestFraudDetector(n_estimators=10, random_seed=5)
    rf.train(X, y)
    proba = rf.predict_proba(X[:10])
    assert proba.shape == (10,)
    assert (proba >= 0).all() and (proba <= 1).all()


def test_random_forest_save_load(tmp_path):
    df = generate_synthetic_fraud_dataset(n_samples=1000, random_seed=6)
    pre = FraudPreprocessor()
    X, y = pre.preprocess(df)
    rf = RandomForestFraudDetector(n_estimators=5, random_seed=6)
    rf.train(X, y)
    path = str(tmp_path / "rf.pkl")
    rf.save(path)
    rf2 = RandomForestFraudDetector()
    rf2.load(path)
    np.testing.assert_allclose(rf.predict_proba(X[:5]),
                               rf2.predict_proba(X[:5]), rtol=1e-5)
