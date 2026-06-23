"""
evaluate.py
===========
Model evaluation, metrics computation, and comparison utilities.

Features:
- Per-model metric computation (accuracy, precision, recall, F1, timing)
- Confusion matrix generation and visualization
- Classification report generation
- Cross-model comparison table
- Model ranking and selection
- Visualization of training history (CNN)

Author: ML Engineering Team
Version: 1.0.0
"""

import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

# Digit class names for display
CLASS_NAMES = [str(i) for i in range(10)]


# ---------------------------------------------------------------------------
# Core Metrics
# ---------------------------------------------------------------------------

def compute_metrics(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_name: str,
    is_keras: bool = False,
    n_inference_samples: int = 1000,
) -> Dict:
    """
    Compute comprehensive evaluation metrics for a model.

    Parameters
    ----------
    model : Any
        Trained sklearn or Keras model.
    X_test : np.ndarray
        Test features.
    y_test : np.ndarray
        True labels.
    model_name : str
        Human-readable model name.
    is_keras : bool
        True if model is a Keras model.
    n_inference_samples : int
        Number of samples to use for inference timing.

    Returns
    -------
    Dict
        Dictionary containing all evaluation metrics.
    """
    logger.info("Evaluating model: %s", model_name)

    # Generate predictions
    if is_keras:
        y_pred_proba = model.predict(X_test, verbose=0)
        y_pred = np.argmax(y_pred_proba, axis=1)
    else:
        y_pred = model.predict(X_test)

    # Core metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    report = classification_report(y_test, y_pred, target_names=CLASS_NAMES, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)

    # Inference time (average per sample)
    sample_size = min(n_inference_samples, len(X_test))
    X_inf_sample = X_test[:sample_size]

    start_inf = time.perf_counter()
    if is_keras:
        _ = model.predict(X_inf_sample, verbose=0)
    else:
        _ = model.predict(X_inf_sample)
    inf_time_total = time.perf_counter() - start_inf
    inf_time_per_sample_ms = (inf_time_total / sample_size) * 1000  # ms

    metrics = {
        "model_name": model_name,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "inference_time_ms_per_sample": inf_time_per_sample_ms,
        "confusion_matrix": cm,
        "classification_report": report,
        "y_pred": y_pred,
        "n_test_samples": len(y_test),
    }

    logger.info(
        "%s → Acc: %.4f | Prec: %.4f | Rec: %.4f | F1: %.4f | Inf: %.3fms/sample",
        model_name,
        acc,
        prec,
        rec,
        f1,
        inf_time_per_sample_ms,
    )
    return metrics


# ---------------------------------------------------------------------------
# Confusion Matrix Visualization
# ---------------------------------------------------------------------------

def plot_confusion_matrix(
    metrics: Dict,
    save_path: Optional[str] = None,
    normalize: bool = True,
) -> None:
    """
    Plot confusion matrix heatmap for a model.

    Parameters
    ----------
    metrics : Dict
        Metrics dict from compute_metrics().
    save_path : Optional[str]
        Path to save the figure.
    normalize : bool
        If True, show normalized (percentage) values.
    """
    cm = metrics["confusion_matrix"]
    model_name = metrics["model_name"]

    if normalize:
        cm_display = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        fmt = ".2f"
        title_suffix = "(Normalized)"
    else:
        cm_display = cm
        fmt = "d"
        title_suffix = "(Raw Counts)"

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm_display,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        ax=ax,
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        linewidths=0.5,
        linecolor="gray",
        cbar_kws={"label": "Normalized Rate" if normalize else "Count"},
    )
    ax.set_title(
        f"Confusion Matrix — {model_name}\n{title_suffix}",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_xlabel("Predicted Label", fontsize=12)
    ax.set_ylabel("True Label", fontsize=12)
    ax.tick_params(axis="both", labelsize=11)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Confusion matrix saved to %s", save_path)
    plt.show()


def plot_all_confusion_matrices(
    all_metrics: List[Dict],
    save_dir: Optional[str] = None,
) -> None:
    """
    Plot confusion matrices for all models in a grid layout.

    Parameters
    ----------
    all_metrics : List[Dict]
        List of metrics dicts from compute_metrics().
    save_dir : Optional[str]
        Directory to save figures.
    """
    n_models = len(all_metrics)
    cols = 3
    rows = (n_models + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 6, rows * 5.5))
    fig.suptitle("Confusion Matrices — All Models", fontsize=18, fontweight="bold")

    axes_flat = axes.flat if hasattr(axes, "flat") else [axes]

    for i, (ax, metrics) in enumerate(zip(axes_flat, all_metrics)):
        cm = metrics["confusion_matrix"].astype(float)
        cm_norm = cm / cm.sum(axis=1, keepdims=True)

        sns.heatmap(
            cm_norm,
            annot=True,
            fmt=".2f",
            cmap="Blues",
            ax=ax,
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
            linewidths=0.3,
            cbar=False,
        )
        ax.set_title(
            f"{metrics['model_name']}\nAcc: {metrics['accuracy']:.4f}",
            fontsize=10,
            fontweight="bold",
        )
        ax.set_xlabel("Predicted", fontsize=9)
        ax.set_ylabel("True", fontsize=9)
        ax.tick_params(labelsize=8)

    # Hide unused axes
    for ax in list(axes_flat)[n_models:]:
        ax.axis("off")

    plt.tight_layout()
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, "all_confusion_matrices.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        logger.info("All confusion matrices saved to %s", path)
    plt.show()


# ---------------------------------------------------------------------------
# Model Comparison
# ---------------------------------------------------------------------------

def build_comparison_table(
    all_metrics: List[Dict],
    training_times: Dict[str, float],
) -> pd.DataFrame:
    """
    Build a comprehensive model comparison DataFrame.

    Parameters
    ----------
    all_metrics : List[Dict]
        List of metrics dicts from compute_metrics().
    training_times : Dict[str, float]
        Dictionary mapping model_name → training_time_seconds.

    Returns
    -------
    pd.DataFrame
        Comparison table sorted by accuracy (descending).
    """
    rows = []
    for m in all_metrics:
        name = m["model_name"]
        rows.append({
            "Model": name,
            "Accuracy (%)": round(m["accuracy"] * 100, 2),
            "Precision (%)": round(m["precision"] * 100, 2),
            "Recall (%)": round(m["recall"] * 100, 2),
            "F1 Score (%)": round(m["f1_score"] * 100, 2),
            "Training Time (s)": round(training_times.get(name, 0), 2),
            "Inference (ms/sample)": round(m["inference_time_ms_per_sample"], 4),
        })

    df = pd.DataFrame(rows)
    df = df.sort_values("Accuracy (%)", ascending=False).reset_index(drop=True)
    df.index += 1  # 1-based ranking
    df.index.name = "Rank"
    return df


def print_comparison_table(df: pd.DataFrame) -> None:
    """Pretty-print the comparison table to console."""
    print("\n" + "=" * 85)
    print("  MODEL PERFORMANCE COMPARISON TABLE")
    print("=" * 85)
    print(df.to_string())
    print("=" * 85 + "\n")


def plot_model_comparison(
    df: pd.DataFrame,
    save_path: Optional[str] = None,
) -> None:
    """
    Create a multi-metric bar chart comparing all models.

    Parameters
    ----------
    df : pd.DataFrame
        Comparison table from build_comparison_table().
    save_path : Optional[str]
        Path to save figure.
    """
    metrics_to_plot = ["Accuracy (%)", "Precision (%)", "Recall (%)", "F1 Score (%)"]
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("Model Performance Comparison", fontsize=18, fontweight="bold")
    axes_flat = axes.flat

    colors = plt.cm.Set2(np.linspace(0, 1, len(df)))  # type: ignore

    for ax, metric in zip(axes_flat, metrics_to_plot):
        bars = ax.bar(
            df["Model"],
            df[metric],
            color=colors,
            edgecolor="black",
            alpha=0.85,
        )
        ax.set_title(metric, fontsize=13, fontweight="bold")
        ax.set_ylabel(metric, fontsize=11)
        ax.set_xticks(range(len(df)))
        ax.set_xticklabels(df["Model"], rotation=25, ha="right", fontsize=9)
        min_val = max(0, df[metric].min() - 5)
        ax.set_ylim(min_val, 101)
        ax.grid(axis="y", alpha=0.4)

        for bar, val in zip(bars, df[metric]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.3,
                f"{val:.2f}%",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Comparison chart saved to %s", save_path)
    plt.show()


def plot_training_times(
    df: pd.DataFrame,
    save_path: Optional[str] = None,
) -> None:
    """
    Plot training time comparison across models.

    Parameters
    ----------
    df : pd.DataFrame
        Comparison table.
    save_path : Optional[str]
        Path to save figure.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    colors = ["#2196F3" if t < 60 else "#F44336" for t in df["Training Time (s)"]]
    bars = ax.bar(
        df["Model"],
        df["Training Time (s)"],
        color=colors,
        edgecolor="black",
        alpha=0.85,
    )
    ax.set_title("Model Training Time Comparison", fontsize=14, fontweight="bold")
    ax.set_ylabel("Training Time (seconds)", fontsize=12)
    ax.set_xticks(range(len(df)))
    ax.set_xticklabels(df["Model"], rotation=20, ha="right")
    ax.grid(axis="y", alpha=0.4)

    for bar, val in zip(bars, df["Training Time (s)"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{val:.1f}s",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Training time chart saved to %s", save_path)
    plt.show()


def plot_inference_speed(
    df: pd.DataFrame,
    save_path: Optional[str] = None,
) -> None:
    """
    Plot inference speed comparison (log scale).

    Parameters
    ----------
    df : pd.DataFrame
        Comparison table.
    save_path : Optional[str]
        Path to save figure.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(df)))  # type: ignore
    bars = ax.bar(
        df["Model"],
        df["Inference (ms/sample)"],
        color=colors,
        edgecolor="black",
        alpha=0.85,
    )
    ax.set_title("Inference Speed Comparison\n(Lower is Faster)", fontsize=14, fontweight="bold")
    ax.set_ylabel("Inference Time (ms per sample)", fontsize=12)
    ax.set_xticks(range(len(df)))
    ax.set_xticklabels(df["Model"], rotation=20, ha="right")
    ax.set_yscale("log")
    ax.grid(axis="y", alpha=0.4)

    for bar, val in zip(bars, df["Inference (ms/sample)"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() * 1.1,
            f"{val:.4f}ms",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Inference speed chart saved to %s", save_path)
    plt.show()


def plot_radar_chart(
    df: pd.DataFrame,
    save_path: Optional[str] = None,
) -> None:
    """
    Plot radar/spider chart comparing model metrics.

    Parameters
    ----------
    df : pd.DataFrame
        Comparison table.
    save_path : Optional[str]
        Path to save figure.
    """
    metrics = ["Accuracy (%)", "Precision (%)", "Recall (%)", "F1 Score (%)"]
    N = len(metrics)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]  # Close polygon

    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))
    colors = plt.cm.tab10(np.linspace(0, 1, len(df)))  # type: ignore

    for i, (_, row) in enumerate(df.iterrows()):
        values = [row[m] for m in metrics]
        values += values[:1]
        ax.plot(angles, values, "o-", linewidth=2, label=row["Model"], color=colors[i])
        ax.fill(angles, values, alpha=0.08, color=colors[i])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics, fontsize=12)
    ax.set_ylim(85, 102)
    ax.set_yticks([87, 90, 93, 96, 99])
    ax.set_yticklabels(["87%", "90%", "93%", "96%", "99%"], fontsize=9)
    ax.set_title("Model Performance Radar Chart", fontsize=15, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=10)
    ax.grid(True, alpha=0.4)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Radar chart saved to %s", save_path)
    plt.show()


# ---------------------------------------------------------------------------
# CNN History Visualization
# ---------------------------------------------------------------------------

def plot_cnn_training_history(
    history: Dict,
    save_path: Optional[str] = None,
) -> None:
    """
    Plot CNN training/validation accuracy and loss curves.

    Parameters
    ----------
    history : Dict
        Keras history.history dict with keys:
        'accuracy', 'val_accuracy', 'loss', 'val_loss'.
    save_path : Optional[str]
        Path to save figure.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("CNN Training History", fontsize=16, fontweight="bold")

    epochs = range(1, len(history["accuracy"]) + 1)

    # Accuracy
    axes[0].plot(epochs, history["accuracy"], "b-o", markersize=4, label="Train Accuracy")
    axes[0].plot(epochs, history["val_accuracy"], "r-o", markersize=4, label="Val Accuracy")
    axes[0].set_title("Accuracy", fontsize=13)
    axes[0].set_xlabel("Epoch", fontsize=11)
    axes[0].set_ylabel("Accuracy", fontsize=11)
    axes[0].legend(fontsize=10)
    axes[0].grid(alpha=0.4)
    axes[0].set_ylim(0.9, 1.01)

    # Loss
    axes[1].plot(epochs, history["loss"], "b-o", markersize=4, label="Train Loss")
    axes[1].plot(epochs, history["val_loss"], "r-o", markersize=4, label="Val Loss")
    axes[1].set_title("Loss", fontsize=13)
    axes[1].set_xlabel("Epoch", fontsize=11)
    axes[1].set_ylabel("Loss", fontsize=11)
    axes[1].legend(fontsize=10)
    axes[1].grid(alpha=0.4)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("CNN history plot saved to %s", save_path)
    plt.show()


def plot_per_class_accuracy(
    metrics: Dict,
    save_path: Optional[str] = None,
) -> None:
    """
    Plot per-class accuracy for a model.

    Parameters
    ----------
    metrics : Dict
        Metrics dict from compute_metrics().
    save_path : Optional[str]
        Path to save figure.
    """
    cm = metrics["confusion_matrix"]
    per_class_acc = cm.diagonal() / cm.sum(axis=1)

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#4CAF50" if a >= 0.99 else "#FF9800" if a >= 0.97 else "#F44336" for a in per_class_acc]
    bars = ax.bar(CLASS_NAMES, per_class_acc * 100, color=colors, edgecolor="black", alpha=0.85)
    ax.axhline(per_class_acc.mean() * 100, color="navy", linestyle="--", linewidth=2,
               label=f"Average: {per_class_acc.mean()*100:.2f}%")
    ax.set_title(f"Per-Class Accuracy — {metrics['model_name']}", fontsize=14, fontweight="bold")
    ax.set_xlabel("Digit Class", fontsize=12)
    ax.set_ylabel("Accuracy (%)", fontsize=12)
    ax.set_ylim(85, 101)
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.4)

    for bar, acc in zip(bars, per_class_acc):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.2,
            f"{acc*100:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Per-class accuracy plot saved to %s", save_path)
    plt.show()


# ---------------------------------------------------------------------------
# Model Selection
# ---------------------------------------------------------------------------

def select_best_model(df: pd.DataFrame) -> str:
    """
    Select the best model based on accuracy.

    Parameters
    ----------
    df : pd.DataFrame
        Comparison table from build_comparison_table().

    Returns
    -------
    str
        Name of the best performing model.
    """
    best_row = df.loc[df["Accuracy (%)"].idxmax()]
    best_name = best_row["Model"]
    logger.info("Best model selected: %s (Accuracy: %.2f%%)", best_name, best_row["Accuracy (%)"])
    return best_name


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("evaluate.py — Import and use functions from this module.")
    print("Example: compute_metrics(model, X_test, y_test, 'My Model')")
