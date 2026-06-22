"""FraudSenseAI - Full Training Pipeline
Usage:
    python training/train.py
    python training/train.py --data data/creditcard.csv
"""

import argparse, os, sys, time
import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ml.data_generator import generate_synthetic_fraud_dataset
from ml.preprocessor   import FraudPreprocessor
from ml.lstm_model     import LSTMFraudDetector
from ml.rf_model       import RandomForestFraudDetector
from ml.risk_scorer    import build_prediction_report
from ml.visualizer     import (plot_class_distribution, plot_training_history,
                               plot_confusion_matrix, plot_roc_curves,
                               plot_risk_distribution, plot_comparison_table,
                               plot_feature_importance)

SEED        = int(os.getenv("RANDOM_SEED",      "42"))
SEQ_LEN     = int(os.getenv("SEQUENCE_LENGTH",   "5"))
LSTM_UNITS  = int(os.getenv("LSTM_UNITS",        "64"))
DROPOUT     = float(os.getenv("LSTM_DROPOUT",   "0.3"))
BATCH       = int(os.getenv("BATCH_SIZE",       "256"))
EPOCHS      = int(os.getenv("EPOCHS",            "20"))
LR          = float(os.getenv("LEARNING_RATE", "0.001"))
OUT_DIR     = os.getenv("OUTPUT_DIR",     "outputs")
PLOTS_DIR   = os.getenv("PLOTS_DIR",     "outputs/plots")
MODEL_PATH  = os.getenv("MODEL_SAVE_PATH","outputs/lstm_model.keras")
SCALER_PATH = os.getenv("SCALER_SAVE_PATH","outputs/scaler.pkl")
RF_PATH     = os.getenv("RF_MODEL_PATH",  "outputs/rf_model.pkl")
DATASET_PATH = os.getenv("DATASET_PATH", "data/creditcard.csv")

os.makedirs(OUT_DIR,   exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)


def section(title):
    print(f"\n{'='*65}\n  {title}\n{'='*65}")


def evaluate_model(y_true, y_proba, threshold=0.5, name="Model"):
    y_pred = (y_proba >= threshold).astype(int)
    m = {
        "accuracy":  float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":    float(recall_score(y_true, y_pred, zero_division=0)),
        "f1":        float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc":   float(roc_auc_score(y_true, y_proba))
                     if len(np.unique(y_true)) > 1 else 0.0,
    }
    print(f"\n  [{name}] threshold={threshold:.3f}")
    for k, v in m.items():
        print(f"    {k:<12}: {v:.4f}")
    return m, y_pred


def main(dataset_path=None):
    t0 = time.time()

    # 1. Load data
    section("1 | Dataset Loading")
    pre = FraudPreprocessor(sequence_length=SEQ_LEN, random_seed=SEED)
    csv = dataset_path or DATASET_PATH
    if csv and os.path.exists(csv):
        df = pre.load_dataset(csv)
    else:
        print("  Generating synthetic dataset (50,000 transactions)...")
        df = generate_synthetic_fraud_dataset(n_samples=50_000, random_seed=SEED)
        os.makedirs("data", exist_ok=True)
        df.to_csv("data/synthetic_fraud.csv", index=False)
        print("  Saved: data/synthetic_fraud.csv")
    stats = pre.explore(df)
    plot_class_distribution(df["Class"].values,
                            os.path.join(PLOTS_DIR, "01_class_distribution.png"))

    # 2. Preprocess
    section("2 | Preprocessing & Normalization")
    X, y = pre.preprocess(df)
    pre.save_scaler(SCALER_PATH)

    # 3. Split: 70% train, 10% val, 20% test - stratified
    section("3 | Train / Val / Test Split")
    X_tr_val, X_te, y_tr_val, y_te = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_tr_val, y_tr_val, test_size=0.125, random_state=SEED, stratify=y_tr_val)
    print(f"  Train: {len(X_tr):,}  Val: {len(X_val):,}  Test: {len(X_te):,}")
    print(f"  Train fraud: {y_tr.sum():,}  Val fraud: {y_val.sum():,}  Test fraud: {y_te.sum():,}")

    # 4. SMOTE for RF only
    section("4 | SMOTE for Random Forest")
    X_sm, y_sm = pre.apply_smote(X_tr, y_tr)

    # 5. Build LSTM sequences from original (imbalanced) data
    section("5 | Sequence Generation for LSTM")
    X_seq_tr,  y_seq_tr  = pre.build_sequences(X_tr,  y_tr)
    X_seq_val, y_seq_val = pre.build_sequences(X_val, y_val)
    X_seq_te,  y_seq_te  = pre.build_sequences(X_te,  y_te)

    # 6. Train LSTM
    section("6 | LSTM - Architecture & Training")
    lstm = LSTMFraudDetector(
        sequence_length=SEQ_LEN, n_features=X.shape[1],
        lstm_units=LSTM_UNITS, dropout=DROPOUT,
        learning_rate=LR, random_seed=SEED,
    )
    lstm.build()
    history = lstm.train(X_seq_tr, y_seq_tr,
                         X_val=X_seq_val, y_val=y_seq_val,
                         epochs=EPOCHS, batch_size=BATCH)
    lstm.save(MODEL_PATH)
    plot_training_history(history, os.path.join(PLOTS_DIR, "02_lstm_training_history.png"))

    # 7. LSTM evaluation
    section("7 | LSTM Evaluation on Test Set")
    lstm_proba = lstm.predict_proba(X_seq_te)
    lstm_metrics, lstm_preds = evaluate_model(
        y_seq_te, lstm_proba, threshold=lstm.threshold, name="LSTM")
    plot_confusion_matrix(y_seq_te, lstm_preds, "LSTM",
                          os.path.join(PLOTS_DIR, "03_lstm_confusion_matrix.png"))

    # 8. Random Forest
    section("8 | Random Forest - Training & Evaluation")
    rf = RandomForestFraudDetector(random_seed=SEED)
    rf.train(X_sm, y_sm)
    rf.save(RF_PATH)
    rf_proba = rf.predict_proba(X_te)
    rf_metrics, rf_preds = evaluate_model(
        y_te, rf_proba, threshold=rf.threshold, name="Random Forest")
    plot_confusion_matrix(y_te, rf_preds, "Random Forest",
                          os.path.join(PLOTS_DIR, "04_rf_confusion_matrix.png"))
    plot_feature_importance(rf.feature_importances(), pre.feature_cols,
                            os.path.join(PLOTS_DIR, "08_feature_importance.png"))

    # 9. ROC curves
    section("9 | ROC-AUC Curves")
    plot_roc_curves(
        {"LSTM": (y_seq_te, lstm_proba), "Random Forest": (y_te, rf_proba)},
        os.path.join(PLOTS_DIR, "05_roc_auc_curves.png"),
    )

    # 10. Risk scoring
    section("10 | Risk Scoring & Classification")
    report = build_prediction_report(lstm_proba, y_seq_te, threshold=lstm.threshold)
    report.to_csv(os.path.join(OUT_DIR, "fraud_predictions.csv"), index=False)
    print(f"\n  Risk breakdown:\n{report['risk_level'].value_counts().to_string()}")
    plot_risk_distribution(report, os.path.join(PLOTS_DIR, "06_risk_distribution.png"))

    # 11. Comparison table
    section("11 | Model Comparison")
    comparison = {"LSTM": lstm_metrics, "Random Forest": rf_metrics}
    plot_comparison_table(comparison, os.path.join(PLOTS_DIR, "07_model_comparison.png"))

    # 12. Save metadata for API
    import json
    meta = {
        "lstm_threshold": lstm.threshold,
        "rf_threshold": rf.threshold,
        "feature_cols": pre.feature_cols,
        "sequence_length": SEQ_LEN,
        "dataset_stats": stats,
        "lstm_metrics": lstm_metrics,
        "rf_metrics": rf_metrics,
    }
    with open(os.path.join(OUT_DIR, "model_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    section(f"DONE in {time.time()-t0:.1f}s")
    print(f"  Outputs: {os.path.abspath(OUT_DIR)}\n")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default=None)
    args = parser.parse_args()
    main(dataset_path=args.data)
