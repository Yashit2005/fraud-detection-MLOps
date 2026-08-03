"""
Final evaluation on held-out test set.
Generates: classification report, ROC curve, PR curve, confusion matrix.
All artifacts logged to MLflow.
"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    average_precision_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

TARGET = "Class"


def evaluate_on_test(
    model,
    test: pd.DataFrame,
    threshold: float = 0.5,
    output_dir: str = "reports/evaluation",
) -> dict:
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    X_test = test.drop(columns=[TARGET])
    y_test = test[TARGET]
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    # --- Core metrics ---
    metrics = {
        "test_roc_auc": roc_auc_score(y_test, y_proba),
        "test_avg_precision": average_precision_score(y_test, y_proba),
        "test_f1": f1_score(y_test, y_pred),
        "test_precision": precision_score(y_test, y_pred),
        "test_recall": recall_score(y_test, y_pred),
        "threshold": threshold,
    }
    mlflow.log_metrics(metrics)
    logger.info(f"Test metrics: {metrics}")

    # --- Classification report ---
    report = classification_report(y_test, y_pred, target_names=["legit", "fraud"])
    logger.info(f"\n{report}")
    report_path = f"{output_dir}/classification_report.txt"
    Path(report_path).write_text(report)
    mlflow.log_artifact(report_path)

    # --- Plots ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # ROC curve
    RocCurveDisplay.from_predictions(y_test, y_proba, ax=axes[0], name="Model")
    axes[0].set_title(f"ROC Curve (AUC = {metrics['test_roc_auc']:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random")
    axes[0].legend()

    # PR curve (more informative than ROC for imbalanced)
    PrecisionRecallDisplay.from_predictions(y_test, y_proba, ax=axes[1], name="Model")
    axes[1].set_title(f"PR Curve (AP = {metrics['test_avg_precision']:.3f})")

    # Confusion matrix
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred,
        display_labels=["Legit", "Fraud"],
        cmap="Blues",
        ax=axes[2],
    )
    axes[2].set_title("Confusion Matrix")

    plt.tight_layout()
    plots_path = f"{output_dir}/evaluation_plots.png"
    plt.savefig(plots_path, dpi=150, bbox_inches="tight")
    plt.close()
    mlflow.log_artifact(plots_path)

    # --- Threshold sweep (precision/recall tradeoff) ---
    _plot_threshold_sweep(y_test, y_proba, output_dir)

    return metrics


def _plot_threshold_sweep(y_test, y_proba, output_dir: str):
    """Show how precision/recall/F1 change across thresholds."""
    thresholds = np.linspace(0.1, 0.9, 50)
    records = []
    for t in thresholds:
        y_pred = (y_proba >= t).astype(int)
        if y_pred.sum() == 0:
            continue
        records.append({
            "threshold": t,
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0),
        })

    df_thresh = pd.DataFrame(records)
    fig, ax = plt.subplots(figsize=(8, 4))
    for col, color in [("precision", "#185FA5"), ("recall", "#993C1D"), ("f1", "#0F6E56")]:
        ax.plot(df_thresh["threshold"], df_thresh[col], label=col, color=color, lw=2)
    ax.axvline(0.5, color="gray", linestyle="--", alpha=0.5, label="default=0.5")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Score")
    ax.set_title("Precision / Recall / F1 vs Decision Threshold")
    ax.legend()
    ax.grid(alpha=0.3)
    path = f"{output_dir}/threshold_sweep.png"
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    mlflow.log_artifact(path)
