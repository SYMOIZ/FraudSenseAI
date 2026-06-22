"""FraudSenseAI - Intelligent Financial Fraud Detection
DWDM Lab Session 15 | Iqra University | Department of Computer Science

Entry point: runs the full pipeline end-to-end.
  python main.py                    # synthetic data (no Kaggle required)
  python main.py --data path/to/creditcard.csv
"""

import argparse
import os
import sys
import time

import numpy as np
from dotenv import load_dotenv
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score)
from sklearn.model_selection import train_test_split

load_dotenv()

SEED         = int(os.getenv("RANDOM_SEED",         "42"))
SEQ_LEN      = int(os.getenv("SEQUENCE_LENGTH",      "5"))
LSTM_UNITS   = int(os.getenv("LSTM_UNITS",           "64"))
DROPOUT      = float(os.getenv("LSTM_DROPOUT",      "0.3"))
BATCH        = int(os.getenv("BATCH_SIZE",          "256"))
EPOCHS       = int(os.getenv("EPOCHS",               "20"))
LR           = float(os.getenv("LEARNING_RATE",  "0.001"))
OUT_DIR      = os.getenv("OUTPUT_DIR",        "outputs")
PLOTS_DIR    = os.getenv("PLOTS_DIR",  "outputs/plots")
MODEL_PATH   = os.getenv("MODEL_SAVE_PATH", "outputs/lstm_model.keras")
SCALER_PATH  = os.getenv("SCALER_SAVE_PATH","outputs/scaler.pkl")
DATASET_PATH = os.getenv("DATASET_PATH", "data/creditcard.csv")

os.makedirs(OUT_DIR,   exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

sys.path.insert(0, os.path.dirname(__file__))
from src.data_generator import generate_synthetic_fraud_dataset
from src.preprocessor   import FraudPreprocessor
from src.lstm_model     import LSTMFraudDetector
from src.ml_model       import RandomForestFraudDetector
from src.risk_scorer    import build_prediction_report
from src.visualizer     import (plot_class_distribution, plot_training_history,
                                plot_confusion_matrix, plot_roc_curves,
                                plot_risk_distribution, plot_comparison_table)


def section(title):
    bar = "=" * 65
    print(f"\n{bar}\n  {title}\n{bar}")


def main(dataset_path=None):
    t0 = time.time()

    # --- 1. Load / Generate dataset ------------------------------------------
    section("1 | Dataset Loading")
    preprocessor = FraudPreprocessor(sequence_length=SEQ_LEN, random_seed=SEED)

    csv = dataset_path or DATASET_PATH
    if csv and os.path.exists(csv):
        df = preprocessor.load_dataset(csv)
    else:
        print("  No CSV found - generating synthetic dataset ...")
        df = generate_synthetic_fraud_dataset(n_samples=50_000, random_seed=SEED)
        csv_out = os.path.join("data", "synthetic_fraud.csv")
        os.makedirs("data", exist_ok=True)
        df.to_csv(csv_out, index=False)
        print(f"  Synthetic data saved to {csv_out}")

    preprocessor.explore(df)

    # --- 2. Preprocessing ----------------------------------------------------
    section("2 | Preprocessing & Normalization")
    X_flat, y_flat = preprocessor.preprocess(df)
    preprocessor.save_scaler(SCALER_PATH)

    # --- 3. Class distribution plot ------------------------------------------
    section("3 | Class Distribution Plot")
    plot_class_distribution(y_flat, os.path.join(PLOTS_DIR, "01_class_distribution.png"))

    # --- 4. Train / test split -----------------------------------------------
    section("4 | Train / Test Split")
    X_tr, X_te, y_tr, y_te = train_test_split(
        X_flat, y_flat, test_size=0.2, random_state=SEED, stratify=y_flat)
    print(f"  Train: {X_tr.shape[0]:,}   Test: {X_te.shape[0]:,}")

    # --- 5. SMOTE on training data -------------------------------------------
    section("5 | SMOTE - Class Imbalance Handling")
    X_sm, y_sm = preprocessor.apply_smote(X_tr, y_tr)

    # --- 6. Sequence generation for LSTM -------------------------------------
    section("6 | Sequence Generation for LSTM")
    X_seq_tr, y_seq_tr = preprocessor.build_sequences(X_sm, y_sm)
    X_seq_te, y_seq_te = preprocessor.build_sequences(X_te, y_te)

    # --- 7. LSTM model -------------------------------------------------------
    section("7 | LSTM Model - Architecture & Training")
    lstm = LSTMFraudDetector(
        sequence_length=SEQ_LEN,
        n_features=X_flat.shape[1],
        lstm_units=LSTM_UNITS,
        dropout=DROPOUT,
        learning_rate=LR,
        random_seed=SEED,
    )
    lstm.build()
    history = lstm.train(X_seq_tr, y_seq_tr, epochs=EPOCHS, batch_size=BATCH)
    lstm.save(MODEL_PATH)

    section("7b | Training History Plots")
    plot_training_history(history, os.path.join(PLOTS_DIR, "02_lstm_training_history.png"))

    # --- 8. LSTM evaluation --------------------------------------------------
    section("8 | LSTM - Test Set Evaluation")
    lstm_proba = lstm.predict_proba(X_seq_te)
    lstm_preds = (lstm_proba >= 0.5).astype(int)

    lstm_metrics = {
        "accuracy":  accuracy_score(y_seq_te, lstm_preds),
        "precision": precision_score(y_seq_te, lstm_preds, zero_division=0),
        "recall":    recall_score(y_seq_te, lstm_preds, zero_division=0),
        "f1":        f1_score(y_seq_te, lstm_preds, zero_division=0),
        "roc_auc":   roc_auc_score(y_seq_te, lstm_proba),
    }
    for k, v in lstm_metrics.items():
        print(f"  {k:<12}: {v:.4f}")

    plot_confusion_matrix(y_seq_te, lstm_preds, "LSTM",
                          os.path.join(PLOTS_DIR, "03_lstm_confusion_matrix.png"))

    # --- 9. Random Forest (comparison) ---------------------------------------
    section("9 | Random Forest - Training & Evaluation")
    rf = RandomForestFraudDetector(random_seed=SEED)
    rf.train(X_sm, y_sm)
    rf.save(os.path.join(OUT_DIR, "rf_model.pkl"))

    rf_proba = rf.predict_proba(X_te)
    rf_preds = rf.predict(X_te)
    rf_metrics = rf.evaluate(X_te, y_te)
    for k, v in rf_metrics.items():
        print(f"  {k:<12}: {v:.4f}")

    plot_confusion_matrix(y_te, rf_preds, "Random Forest",
                          os.path.join(PLOTS_DIR, "04_rf_confusion_matrix.png"))

    # --- 10. ROC-AUC comparison ----------------------------------------------
    section("10 | ROC-AUC Curves")
    plot_roc_curves(
        {
            "LSTM":          (y_seq_te, lstm_proba),
            "Random Forest": (y_te,     rf_proba),
        },
        os.path.join(PLOTS_DIR, "05_roc_auc_curves.png")
    )

    # --- 11. Risk scoring ----------------------------------------------------
    section("11 | Risk Scoring & Classification")
    lstm_report = build_prediction_report(lstm_proba, y_seq_te)
    report_path = os.path.join(OUT_DIR, "fraud_predictions.csv")
    lstm_report.to_csv(report_path, index=False)
    print(f"  Prediction report saved to {report_path}")
    print(f"\n  Risk level breakdown:")
    print(lstm_report["risk_level"].value_counts().to_string())
    print(f"\n  Sample predictions (10 highest-risk):")
    print(lstm_report.nlargest(10, "risk_score")[
        ["fraud_probability", "risk_score", "risk_level", "predicted_fraud", "actual_fraud"]
    ].to_string(index=False))

    plot_risk_distribution(lstm_report,
                           os.path.join(PLOTS_DIR, "06_risk_distribution.png"))

    # --- 12. Comparison table ------------------------------------------------
    section("12 | Model Comparison Table")
    comparison = {
        "LSTM":          lstm_metrics,
        "Random Forest": rf_metrics,
    }
    for model, m in comparison.items():
        print(f"\n  {model}:")
        for k, v in m.items():
            print(f"    {k:<12}: {v:.4f}")

    plot_comparison_table(comparison,
                          os.path.join(PLOTS_DIR, "07_model_comparison.png"))

    elapsed = time.time() - t0
    section(f"DONE - Total time: {elapsed:.1f}s")
    print(f"\n  All outputs: {os.path.abspath(OUT_DIR)}")
    print(f"  Plots:       {os.path.abspath(PLOTS_DIR)}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FraudSenseAI - Financial Fraud Detection")
    parser.add_argument("--data", type=str, default=None,
                        help="Path to creditcard.csv (omit to use synthetic data)")
    args = parser.parse_args()
    main(dataset_path=args.data)
