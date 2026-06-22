"""All plot generation for lab report and Streamlit."""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (confusion_matrix, roc_curve, auc,
                             ConfusionMatrixDisplay)

sns.set_theme(style="whitegrid", font_scale=1.1)
COLORS = {"Legit": "#2196F3", "Fraud": "#F44336",
          "Low": "#4CAF50", "Medium": "#FFC107", "High": "#F44336"}


def _save(fig, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_class_distribution(y: np.ndarray, save_path: str) -> None:
    counts = pd.Series(y).value_counts().rename({0: "Legit", 1: "Fraud"})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.bar(counts.index, counts.values,
            color=[COLORS[k] for k in counts.index], width=0.5, edgecolor="black")
    ax1.set_title("Class Distribution (Count)")
    ax1.set_ylabel("Count")
    for i, (label, v) in enumerate(counts.items()):
        ax1.text(i, v + 30, f"{v:,}", ha="center", fontweight="bold")
    ax2.pie(counts.values, labels=counts.index,
            colors=[COLORS[k] for k in counts.index],
            autopct="%1.2f%%", startangle=140,
            wedgeprops={"edgecolor": "white", "linewidth": 1.5})
    ax2.set_title("Class Ratio")
    fig.suptitle("FraudSenseAI - Class Distribution", fontsize=14, fontweight="bold")
    _save(fig, save_path)


def plot_training_history(history: dict, save_path: str) -> None:
    keys = [k for k in ("loss", "pr_auc", "precision", "recall")
            if k in history]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, metric in zip(axes.flat, keys):
        ax.plot(history[metric], label="Train", linewidth=2)
        if f"val_{metric}" in history:
            ax.plot(history[f"val_{metric}"], label="Val", linewidth=2, linestyle="--")
        ax.set_title(metric.upper())
        ax.set_xlabel("Epoch")
        ax.legend()
    fig.suptitle("LSTM Training History", fontsize=14, fontweight="bold")
    plt.tight_layout()
    _save(fig, save_path)


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                          title: str, save_path: str) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay(cm, display_labels=["Legit", "Fraud"]).plot(
        ax=ax, colorbar=True, cmap="Blues")
    ax.set_title(f"Confusion Matrix - {title}", fontsize=13, fontweight="bold")
    _save(fig, save_path)


def plot_roc_curves(results: dict, save_path: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 7))
    palette = ["#E91E63", "#2196F3", "#4CAF50"]
    for (name, (y_true, y_proba)), color in zip(results.items(), palette):
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        ax.plot(fpr, tpr, color=color, linewidth=2.5,
                label=f"{name} (AUC={auc(fpr, tpr):.4f})")
    ax.plot([0, 1], [0, 1], "k--", label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC-AUC Curves", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right")
    _save(fig, save_path)


def plot_risk_distribution(report_df: pd.DataFrame, save_path: str) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fraud_p = report_df.loc[report_df["actual_fraud"] == 1, "fraud_probability"]
    legit_p = report_df.loc[report_df["actual_fraud"] == 0, "fraud_probability"]
    ax1.hist(legit_p.sample(min(500, len(legit_p))), bins=40,
             alpha=0.7, color=COLORS["Legit"], label="Legit")
    ax1.hist(fraud_p, bins=40, alpha=0.7, color=COLORS["Fraud"], label="Fraud")
    ax1.axvline(0.5, color="black", linestyle="--", label="Threshold")
    ax1.set_title("Fraud Probability Distribution")
    ax1.legend()
    risk_counts = report_df["risk_level"].value_counts().reindex(["Low", "Medium", "High"])
    bars = ax2.bar(risk_counts.index, risk_counts.values,
                   color=[COLORS[r] for r in risk_counts.index], edgecolor="black", width=0.5)
    for bar, val in zip(bars, risk_counts.values):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2,
                 f"{val:,}", ha="center", fontweight="bold")
    ax2.set_title("Transactions by Risk Level")
    fig.suptitle("Risk Scoring Analysis", fontsize=14, fontweight="bold")
    _save(fig, save_path)


def plot_comparison_table(results: dict, save_path: str) -> None:
    df = pd.DataFrame(results).T.round(4)
    df.columns = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.axis("off")
    tbl = ax.table(cellText=df.values, colLabels=df.columns, rowLabels=df.index,
                   cellLoc="center", loc="center",
                   colColours=["#E3F2FD"] * len(df.columns))
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(12)
    tbl.scale(1.4, 2)
    ax.set_title("Model Comparison", fontsize=13, fontweight="bold", pad=20)
    _save(fig, save_path)


def plot_feature_importance(importances: np.ndarray, feature_names: list,
                            save_path: str) -> None:
    top_n = 15
    indices = np.argsort(importances)[-top_n:]
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh([feature_names[i] for i in indices],
            importances[indices], color="#2196F3", edgecolor="black")
    ax.set_title(f"Top {top_n} Feature Importances (Random Forest)",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    _save(fig, save_path)
