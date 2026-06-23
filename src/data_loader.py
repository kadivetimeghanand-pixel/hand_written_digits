"""
data_loader.py
==============
MNIST dataset loading, inspection, and exploratory data analysis utilities.

This module provides:
- Dataset loading from Keras/TensorFlow
- Shape, dtype, and memory analysis
- Class distribution analysis
- Missing value and duplicate detection
- Visualization utilities for EDA

Author: ML Engineering Team
Version: 1.0.0
"""

import logging
import os
import sys
from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from tensorflow.keras.datasets import mnist  # type: ignore

# ---------------------------------------------------------------------------
# Logger Setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Dataset Loading
# ---------------------------------------------------------------------------

def load_mnist() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load the MNIST dataset from Keras datasets.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        (X_train, y_train, X_test, y_test) where:
        - X_train shape: (60000, 28, 28)  - uint8 pixel values 0-255
        - y_train shape: (60000,)          - int labels 0-9
        - X_test  shape: (10000, 28, 28)
        - y_test  shape: (10000,)

    Raises
    ------
    RuntimeError
        If dataset cannot be loaded.

    Example
    -------
    >>> X_train, y_train, X_test, y_test = load_mnist()
    >>> print(X_train.shape)
    (60000, 28, 28)
    """
    try:
        logger.info("Loading MNIST dataset from Keras...")
        (X_train, y_train), (X_test, y_test) = mnist.load_data()
        logger.info(
            "Dataset loaded successfully. "
            "Train: %s | Test: %s",
            X_train.shape,
            X_test.shape,
        )
        return X_train, y_train, X_test, y_test
    except Exception as exc:
        logger.error("Failed to load MNIST dataset: %s", exc)
        raise RuntimeError(f"Could not load MNIST: {exc}") from exc


# ---------------------------------------------------------------------------
# Dataset Inspection
# ---------------------------------------------------------------------------

def get_dataset_info(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Dict:
    """
    Compute comprehensive dataset statistics.

    Parameters
    ----------
    X_train : np.ndarray
        Training images array of shape (N, 28, 28).
    y_train : np.ndarray
        Training labels array of shape (N,).
    X_test : np.ndarray
        Test images array of shape (M, 28, 28).
    y_test : np.ndarray
        Test labels array of shape (M,).

    Returns
    -------
    Dict
        Dictionary containing dataset metadata including shapes, dtypes,
        memory usage, class distribution, missing values, and duplicates.

    Example
    -------
    >>> info = get_dataset_info(X_train, y_train, X_test, y_test)
    >>> print(info['train_shape'])
    (60000, 28, 28)
    """
    logger.info("Computing dataset statistics...")

    # Flatten for duplicate/missing checks
    X_train_flat = X_train.reshape(len(X_train), -1)
    X_test_flat = X_test.reshape(len(X_test), -1)

    # Class distribution
    unique_train, counts_train = np.unique(y_train, return_counts=True)
    unique_test, counts_test = np.unique(y_test, return_counts=True)

    class_dist_train = dict(zip(unique_train.tolist(), counts_train.tolist()))
    class_dist_test = dict(zip(unique_test.tolist(), counts_test.tolist()))

    # Memory usage (in MB)
    train_mem_mb = X_train.nbytes / (1024 ** 2)
    test_mem_mb = X_test.nbytes / (1024 ** 2)

    # Duplicate detection (sample 10k for performance)
    sample_size = min(10000, len(X_train_flat))
    rng = np.random.default_rng(42)
    idx = rng.choice(len(X_train_flat), sample_size, replace=False)
    sample_flat = X_train_flat[idx]
    df_sample = pd.DataFrame(sample_flat)
    n_duplicates = df_sample.duplicated().sum()

    # Missing values (NaN check — MNIST should have none)
    n_missing_train = np.isnan(X_train.astype(float)).sum()
    n_missing_test = np.isnan(X_test.astype(float)).sum()

    info = {
        # Shapes
        "train_shape": X_train.shape,
        "test_shape": X_test.shape,
        "train_labels_shape": y_train.shape,
        "test_labels_shape": y_test.shape,
        "image_height": X_train.shape[1],
        "image_width": X_train.shape[2],
        "num_pixels": X_train.shape[1] * X_train.shape[2],
        # Data types
        "image_dtype": str(X_train.dtype),
        "label_dtype": str(y_train.dtype),
        "pixel_min": int(X_train.min()),
        "pixel_max": int(X_train.max()),
        "pixel_mean": float(X_train.mean()),
        "pixel_std": float(X_train.std()),
        # Counts
        "num_train_samples": len(X_train),
        "num_test_samples": len(X_test),
        "num_classes": len(unique_train),
        "class_labels": unique_train.tolist(),
        # Class distribution
        "class_dist_train": class_dist_train,
        "class_dist_test": class_dist_test,
        # Quality checks
        "missing_values_train": int(n_missing_train),
        "missing_values_test": int(n_missing_test),
        "duplicate_images_train_sample": int(n_duplicates),
        "duplicate_check_sample_size": sample_size,
        # Memory
        "train_memory_mb": round(train_mem_mb, 2),
        "test_memory_mb": round(test_mem_mb, 2),
        "total_memory_mb": round(train_mem_mb + test_mem_mb, 2),
    }

    logger.info("Dataset statistics computed.")
    return info


def print_dataset_report(info: Dict) -> None:
    """
    Print a formatted dataset summary report to stdout.

    Parameters
    ----------
    info : Dict
        Dictionary returned by :func:`get_dataset_info`.
    """
    separator = "=" * 65
    print(f"\n{separator}")
    print("  MNIST DATASET INSPECTION REPORT")
    print(separator)

    print("\n📐 SHAPES & DIMENSIONS")
    print(f"  Training Images  : {info['train_shape']}")
    print(f"  Training Labels  : {info['train_labels_shape']}")
    print(f"  Test Images      : {info['test_shape']}")
    print(f"  Test Labels      : {info['test_labels_shape']}")
    print(f"  Image Size       : {info['image_height']} x {info['image_width']} pixels")
    print(f"  Total Pixels     : {info['num_pixels']:,}")

    print("\n🔢 DATA TYPES & PIXEL STATISTICS")
    print(f"  Image Dtype      : {info['image_dtype']}")
    print(f"  Label Dtype      : {info['label_dtype']}")
    print(f"  Pixel Range      : [{info['pixel_min']} - {info['pixel_max']}]")
    print(f"  Pixel Mean       : {info['pixel_mean']:.4f}")
    print(f"  Pixel Std Dev    : {info['pixel_std']:.4f}")

    print("\n📊 CLASS DISTRIBUTION (Training Set)")
    total = info["num_train_samples"]
    for cls, cnt in sorted(info["class_dist_train"].items()):
        bar = "█" * int(cnt / total * 40)
        pct = cnt / total * 100
        print(f"  Digit {cls}: {cnt:5d} ({pct:.1f}%)  {bar}")

    print("\n✅ DATA QUALITY CHECKS")
    print(f"  Missing Values (Train) : {info['missing_values_train']}")
    print(f"  Missing Values (Test)  : {info['missing_values_test']}")
    print(
        f"  Duplicate Images (sample of {info['duplicate_check_sample_size']:,}) "
        f": {info['duplicate_images_train_sample']}"
    )

    print("\n💾 MEMORY USAGE")
    print(f"  Training Set     : {info['train_memory_mb']:.2f} MB")
    print(f"  Test Set         : {info['test_memory_mb']:.2f} MB")
    print(f"  Total            : {info['total_memory_mb']:.2f} MB")

    print(f"\n{separator}\n")


# ---------------------------------------------------------------------------
# Visualization Functions
# ---------------------------------------------------------------------------

def plot_random_samples(
    X: np.ndarray,
    y: np.ndarray,
    n_samples: int = 25,
    seed: int = 42,
    save_path: Optional[str] = None,
) -> None:
    """
    Display a grid of randomly selected digit images.

    Parameters
    ----------
    X : np.ndarray
        Images array of shape (N, 28, 28).
    y : np.ndarray
        Labels array of shape (N,).
    n_samples : int
        Number of images to display (default: 25).
    seed : int
        Random seed for reproducibility.
    save_path : Optional[str]
        If provided, saves the figure to this path.
    """
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(X), n_samples, replace=False)

    cols = 5
    rows = (n_samples + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(12, rows * 2.5))
    fig.suptitle("Random Sample of MNIST Digits", fontsize=16, fontweight="bold", y=1.02)

    for i, ax in enumerate(axes.flat):
        if i < n_samples:
            ax.imshow(X[indices[i]], cmap="gray", interpolation="nearest")
            ax.set_title(f"Label: {y[indices[i]]}", fontsize=10, pad=4)
            ax.axis("off")
        else:
            ax.axis("off")

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Saved random samples plot to %s", save_path)
    plt.show()


def plot_class_distribution(
    y_train: np.ndarray,
    y_test: np.ndarray,
    save_path: Optional[str] = None,
) -> None:
    """
    Plot class frequency distribution for train and test sets.

    Parameters
    ----------
    y_train : np.ndarray
        Training labels.
    y_test : np.ndarray
        Test labels.
    save_path : Optional[str]
        Path to save the figure.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Class Distribution Analysis", fontsize=16, fontweight="bold")

    for ax, y, title, color in zip(
        axes,
        [y_train, y_test],
        ["Training Set (60,000 samples)", "Test Set (10,000 samples)"],
        ["steelblue", "coral"],
    ):
        unique, counts = np.unique(y, return_counts=True)
        bars = ax.bar(unique, counts, color=color, edgecolor="black", alpha=0.85, width=0.6)
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("Digit Class", fontsize=11)
        ax.set_ylabel("Sample Count", fontsize=11)
        ax.set_xticks(range(10))
        ax.set_ylim(0, max(counts) * 1.15)

        # Annotate bars
        for bar, count in zip(bars, counts):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 50,
                f"{count:,}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

        # Add percentage line
        ax2 = ax.twinx()
        pcts = counts / counts.sum() * 100
        ax2.plot(unique, pcts, "r--o", markersize=5, linewidth=2, label="% of total")
        ax2.set_ylabel("Percentage (%)", fontsize=11, color="red")
        ax2.tick_params(axis="y", labelcolor="red")
        ax2.set_ylim(0, max(pcts) * 1.15)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Saved class distribution plot to %s", save_path)
    plt.show()


def plot_pixel_intensity_histogram(
    X_train: np.ndarray,
    save_path: Optional[str] = None,
) -> None:
    """
    Plot pixel intensity distribution histogram for the training set.

    Parameters
    ----------
    X_train : np.ndarray
        Training images of shape (N, 28, 28).
    save_path : Optional[str]
        Path to save the figure.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Pixel Intensity Distribution", fontsize=16, fontweight="bold")

    # Overall distribution
    all_pixels = X_train.flatten()
    axes[0].hist(all_pixels, bins=50, color="steelblue", edgecolor="black", alpha=0.8)
    axes[0].set_title("All Pixel Values (Raw 0-255)", fontsize=13)
    axes[0].set_xlabel("Pixel Intensity", fontsize=11)
    axes[0].set_ylabel("Frequency", fontsize=11)
    axes[0].axvline(all_pixels.mean(), color="red", linestyle="--", linewidth=2, label=f"Mean: {all_pixels.mean():.1f}")
    axes[0].legend(fontsize=10)

    # Per-class mean pixel value
    mean_per_class = []
    classes = sorted(np.unique(X_train[:, 0, 0]))  # workaround: use actual class labels
    ax = axes[1]
    colors_per_digit = plt.cm.tab10(np.linspace(0, 1, 10))  # type: ignore

    # Sample pixel histogram per digit class
    n_samples_per_class = 1000
    rng = np.random.default_rng(42)
    for digit in range(10):
        # Get indices for this digit (need y_train — skip class-wise in this util, use global)
        pass

    # Global normalized histogram
    axes[1].hist(all_pixels / 255.0, bins=50, color="coral", edgecolor="black", alpha=0.8)
    axes[1].set_title("Normalized Pixel Values (0.0-1.0)", fontsize=13)
    axes[1].set_xlabel("Pixel Intensity (Normalized)", fontsize=11)
    axes[1].set_ylabel("Frequency", fontsize=11)
    axes[1].axvline(
        (all_pixels / 255.0).mean(),
        color="darkred",
        linestyle="--",
        linewidth=2,
        label=f"Mean: {(all_pixels/255.0).mean():.4f}",
    )
    axes[1].legend(fontsize=10)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Saved pixel intensity histogram to %s", save_path)
    plt.show()


def plot_average_digit_images(
    X_train: np.ndarray,
    y_train: np.ndarray,
    save_path: Optional[str] = None,
) -> None:
    """
    Display the average image for each digit class (0-9).

    Parameters
    ----------
    X_train : np.ndarray
        Training images of shape (N, 28, 28).
    y_train : np.ndarray
        Training labels.
    save_path : Optional[str]
        Path to save the figure.
    """
    fig, axes = plt.subplots(2, 5, figsize=(14, 6))
    fig.suptitle("Average Digit Images per Class", fontsize=16, fontweight="bold")

    for digit, ax in zip(range(10), axes.flat):
        mask = y_train == digit
        avg_image = X_train[mask].mean(axis=0)
        im = ax.imshow(avg_image, cmap="hot", interpolation="nearest")
        ax.set_title(f"Digit: {digit}\n(n={mask.sum():,})", fontsize=10, fontweight="bold")
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Saved average digit images to %s", save_path)
    plt.show()


def plot_class_wise_samples(
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_per_class: int = 5,
    seed: int = 42,
    save_path: Optional[str] = None,
) -> None:
    """
    Display n_per_class sample images for each digit class.

    Parameters
    ----------
    X_train : np.ndarray
        Training images.
    y_train : np.ndarray
        Training labels.
    n_per_class : int
        Number of samples per class to display.
    seed : int
        Random seed.
    save_path : Optional[str]
        Path to save the figure.
    """
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(10, n_per_class, figsize=(n_per_class * 1.8, 22))
    fig.suptitle("Class-wise Sample Images (MNIST)", fontsize=16, fontweight="bold")

    for digit in range(10):
        class_indices = np.where(y_train == digit)[0]
        selected = rng.choice(class_indices, n_per_class, replace=False)
        for j, idx in enumerate(selected):
            ax = axes[digit, j]
            ax.imshow(X_train[idx], cmap="gray", interpolation="nearest")
            ax.axis("off")
            if j == 0:
                ax.set_ylabel(f"  {digit}  ", rotation=0, fontsize=12, fontweight="bold", labelpad=20)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Saved class-wise samples to %s", save_path)
    plt.show()


# ---------------------------------------------------------------------------
# Main (Quick Test)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    X_train, y_train, X_test, y_test = load_mnist()
    info = get_dataset_info(X_train, y_train, X_test, y_test)
    print_dataset_report(info)
    plot_random_samples(X_train, y_train)
    plot_class_distribution(y_train, y_test)
    plot_pixel_intensity_histogram(X_train)
    plot_average_digit_images(X_train, y_train)
    plot_class_wise_samples(X_train, y_train)
