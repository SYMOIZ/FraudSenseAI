"""All plot generation for the FraudSenseAI lab report."""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # headless rendering — no display required
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (confusion_matrix, roc_curve, auc,
                             ConfusionMatrixDisplay)

PALETTE = {"Legit": "#2196F3", "Fraud": "#F44336"}
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)


def _save(fig: plt.Figure, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_class_distribution(y: np.ndarray, save_path: str) -> None:
    counts = pd.Series(y).value_counts().rename({0: "Legit", 1: "Fraud"})
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    colors = [PALETTE["Legit"], PALETTE["Fraud"]]
    axes[0].bar(counts.index, counts.values, color=colors, width=0.5, edgecolor="black")
    axes[0].set_title("Transaction Class Distribution (Count)")
    axes[0].set_ylabel("Count")
    for i, (label, v) in enumerate(counts.items()):
        axes[0].text(i, v + 50, f"{v:,}", ha="center", fontsize=11, fontweight="bold")

    axes[1].pie(counts.values, labels=counts.index, colors=colors,
                autopct="%1.2f%%", startangle=140,
                wedgeprops={"edgecolor": "white", "linewidth": 1.5})
    axes[1].set_title("Class Ratio (Pie Chart)")

    fig.suptitle("FraudSenseAI — Class Distribution Analysis", fontsize=14, fontweight="bold")
    _save(fig, save_path)


def plot_training_history(history: dict, save_path: str) -> None:
    metrics = ["loss", "auc", "precision", "recall"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for ax, metric in zip(axes.flat, metrics):
        val_key = f"val_{metric}"
        ax.plot(history[metric], label="Train", linewidth=2)
        if val_key in history:
            ax.plot(history[val_key], label="Validation", linewidth=2, linestyle="--")
        ax.set_title(metric.replace("_", " ").title())
        ax.set_xlabel("Epoch")
        ax.set_ylabel(metric)
        ax.legend()

    fig.suptitle("LSTM Training History", fontsize=14, fontweight="bold")
    plt.tight_layout()
    _save(fig, save_path)


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                          title: str, save_path: str) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    disp = ConfusionMatrixDisplay(cm, display_labels=["Legit", "Fraud"])
    disp.plot(ax=ax, colorbar=True, cmap="Blues")
    ax.set_title(f"Confusion Matrix — {title}", fontsize=13, fontweight="bold")
    _save(fig, save_path)


def plot_roc_curves(results: dict, save_path: str) -> None:
    """results = {model_name: (y_true, y_proba)}"""
    fig, ax = plt.subplots(figsize=(9, 7))
    colors = ["#E91E63", "#2196F3", "#4CAF50"]
    for (name, (y_true, y_proba)), color in zip(results.items(), colors):
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=color, linewidth=2.5,
                label=f"{name} (AUC = {roc_auc:.4f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Classifier")
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC-AUC Curves — LSTM vs Random Forest", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=11)
    _save(fig, save_path)


def plot_risk_distribution(report_df: pd.DataFrame, save_path: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Histogram of fraud probabilities
    fraud_proba = report_df.loc[report_df["actual_fraud"] == 1, "fraud_probability"]
    legit_proba = report_df.loc[report_df["actual_fraud"] == 0, "fraud_probability"]
    axes[0].hist(legit_proba.sample(min(500, len(legit_proba))), bins=40,
                 alpha=0.7, color=PALETTE["Legit"], label="Legit")
    axes[0].hist(fraud_proba, bins=40, alpha=0.7, color=PALETTE["Fraud"], label="Fraud")
    axes[0].axvline(0.5, color="black", linestyle="--", label="Threshold 0.5")
    axes[0].set_title("Fraud Probability Distribution")
    axes[0].set_xlabel("Fraud Probability")
    axes[0].set_ylabel("Count")
    axes[0].legend()

    # Risk level breakdown
    risk_counts = report_df["risk_level"].value_counts().reindex(["Low", "Medium", "High"])
    risk_colors = ["#4CAF50", "#FFC107", "#F44336"]
    bars = axes[1].bar(risk_counts.index, risk_counts.values, color=risk_colors,
                       edgecolor="black", width=0.5)
    for bar, val in zip(bars, risk_counts.values):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 5,
                     f"{val:,}", ha="center", fontweight="bold")
    axes[1].set_title("Transactions by Risk Level")
    axes[1].set_ylabel("Count")

    fig.suptitle("FraudSenseAI — Risk Scoring Analysis", fontsize=14, fontweight="bold")
    _save(fig, save_path)


def plot_comparison_table(results: dict, save_path: str) -> None:
    """results = {model_name: {metric: value}}"""
    df = pd.DataFrame(results).T.round(4)
    df.columns = ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]

    fig, ax = plt.subplots(figsize=(10, 3))
    ax.axis("off")
    tbl = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        rowLabels=df.index,
        cellLoc="center",
        loc="center",
        colColours=["#E3F2FD"] * len(df.columns),
        rowColours=["#FCE4EC", "#E8F5E9"],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(12)
    tbl.scale(1.4, 2)
    ax.set_title("Model Comparison — LSTM vs Random Forest",
                 fontsize=13, fontweight="bold", pad=20)
    _save(fig, save_path)
