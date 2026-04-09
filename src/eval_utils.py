"""
eval_utils.py
Evaluation utilities for BERT family benchmark
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    f1_score,
    accuracy_score
)

def compute_metrics(eval_pred):
    """Compute accuracy and F1 — used by HF Trainer"""
    logits, labels = eval_pred
    predictions    = np.argmax(logits, axis=-1)
    return {
        "accuracy": round(accuracy_score(labels, predictions), 4),
        "f1":       round(
            f1_score(labels, predictions, average="weighted"), 4
        )
    }

def plot_confusion_matrix(y_true, y_pred, model_name,
                           save_path=None):
    """Plot and optionally save confusion matrix"""
    cm  = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Negative", "Positive"],
        yticklabels=["Negative", "Positive"],
        ax=ax, linewidths=1, linecolor="white"
    )
    ax.set_title(f"Confusion matrix — {model_name}",
                 fontsize=12, fontweight="bold")
    ax.set_ylabel("True label")
    ax.set_xlabel("Predicted label")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()
    print(classification_report(
        y_true, y_pred,
        target_names=["Negative", "Positive"]
    ))
