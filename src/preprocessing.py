"""
preprocessing.py
================
Data preprocessing pipeline for MNIST handwritten digit recognition.

Responsibilities:
- Pixel normalization (0-255 → 0.0-1.0)
- Image reshaping for CNN (add channel dimension)
- Train/validation/test splitting
- Reproducible random seeding
- EDA visualizations (heatmaps, variance maps, pixel density)

Author: ML Engineering Team
Version: 1.0.0
"""

import logging
import os
from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

def normalize_images(X: np.ndarray) -> np.ndarray:
    """
    Normalize pixel values from [0, 255] to [0.0, 1.0].

    Parameters
    ----------
    X : np.ndarray
        Raw image array with uint8 pixel values in range [0, 255].

    Returns
    -------
    np.ndarray
        Float32 array with values in [0.0, 1.0].

    Example
    -------
    >>> X_norm = normalize_images(X_train)
    >>> print(X_norm.min(), X_norm.max())
    0.0 1.0
    """
    logger.info("Normalizing images: shape=%s, dtype=%s", X.shape, X.dtype)
    X_norm = X.astype(np.float32) / 255.0
    logger.info("Normalization complete. Range: [%.4f, %.4f]", X_norm.min(), X_norm.max())
    return X_norm


# ---------------------------------------------------------------------------
# Reshaping
# ---------------------------------------------------------------------------

def reshape_for_cnn(X: np.ndarray) -> np.ndarray:
    """
    Reshape images for CNN input by adding channel dimension.

    Transforms shape (N, 28, 28) → (N, 28, 28, 1) to match
    TensorFlow/Keras Conv2D expected input format (channels-last).

    Parameters
    ----------
    X : np.ndarray
        Images of shape (N, 28, 28).

    Returns
    -------
    np.ndarray
        Reshaped images of shape (N, 28, 28, 1).

    Example
    -------
    >>> X_cnn = reshape_for_cnn(X_norm)
    >>> print(X_cnn.shape)
    (60000, 28, 28, 1)
    """
    if X.ndim == 3:
        X_reshaped = X[..., np.newaxis]  # Add channel dimension
        logger.info("Reshaped for CNN: %s → %s", X.shape, X_reshaped.shape)
        return X_reshaped
    elif X.ndim == 4:
        logger.info("Images already 4D (channel present): %s", X.shape)
        return X
    else:
        raise ValueError(f"Expected 3D or 4D array, got shape: {X.shape}")


def flatten_images(X: np.ndarray) -> np.ndarray:
    """
    Flatten images to 1D vectors for sklearn models.

    Transforms (N, 28, 28) or (N, 28, 28, 1) → (N, 784).

    Parameters
    ----------
    X : np.ndarray
        Images array.

    Returns
    -------
    np.ndarray
        Flattened array of shape (N, 784).

    Example
    -------
    >>> X_flat = flatten_images(X_norm)
    >>> print(X_flat.shape)
    (60000, 784)
    """
    n_samples = X.shape[0]
    X_flat = X.reshape(n_samples, -1)
    logger.info("Flattened images: %s → %s", X.shape, X_flat.shape)
    return X_flat


# ---------------------------------------------------------------------------
# Train / Validation / Test Split
# ---------------------------------------------------------------------------

def split_data(
    X: np.ndarray,
    y: np.ndarray,
    validation_split: float = 0.1,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split data into training and validation sets.

    Note: MNIST already provides a separate test set (10k samples).
    This function further splits the training set into train/validation.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix.
    y : np.ndarray
        Labels.
    validation_split : float
        Fraction of training data to use for validation (default: 0.1).
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    Tuple of (X_train, X_val, y_train, y_val)

    Example
    -------
    >>> X_tr, X_val, y_tr, y_val = split_data(X_norm, y_train, 0.1)
    >>> print(X_tr.shape, X_val.shape)
    (54000, 28, 28) (6000, 28, 28)
    """
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=validation_split,
        random_state=random_state,
        stratify=y,  # Maintain class balance
    )
    logger.info(
        "Data split: Train=%d | Val=%d (stratified, seed=%d)",
        len(X_train),
        len(X_val),
        random_state,
    )
    return X_train, X_val, y_train, y_val


# ---------------------------------------------------------------------------
# One-Hot Encoding
# ---------------------------------------------------------------------------

def one_hot_encode(y: np.ndarray, num_classes: int = 10) -> np.ndarray:
    """
    Convert integer labels to one-hot encoded vectors.

    Parameters
    ----------
    y : np.ndarray
        Integer labels of shape (N,).
    num_classes : int
        Number of classes (default: 10 for MNIST).

    Returns
    -------
    np.ndarray
        One-hot encoded array of shape (N, num_classes).

    Example
    -------
    >>> y_oh = one_hot_encode(y_train)
    >>> print(y_oh.shape)
    (54000, 10)
    """
    y_ohe = np.zeros((len(y), num_classes), dtype=np.float32)
    y_ohe[np.arange(len(y)), y] = 1.0
    logger.info("One-hot encoded labels: %s → %s", y.shape, y_ohe.shape)
    return y_ohe


# ---------------------------------------------------------------------------
# Full Preprocessing Pipeline
# ---------------------------------------------------------------------------

def preprocess_pipeline(
    X_train_raw: np.ndarray,
    y_train_raw: np.ndarray,
    X_test_raw: np.ndarray,
    y_test_raw: np.ndarray,
    validation_split: float = 0.1,
    random_state: int = 42,
) -> Dict[str, np.ndarray]:
    """
    Full preprocessing pipeline for MNIST dataset.

    Steps:
    1. Normalize pixels to [0, 1]
    2. Create CNN-ready versions (4D arrays with channel dimension)
    3. Flatten for sklearn models
    4. Train/validation split
    5. One-hot encode labels

    Parameters
    ----------
    X_train_raw : np.ndarray
        Raw training images (60000, 28, 28).
    y_train_raw : np.ndarray
        Training labels (60000,).
    X_test_raw : np.ndarray
        Raw test images (10000, 28, 28).
    y_test_raw : np.ndarray
        Test labels (10000,).
    validation_split : float
        Fraction for validation set.
    random_state : int
        Random seed.

    Returns
    -------
    Dict[str, np.ndarray]
        Dictionary with keys:
        - 'X_train_flat'   : (N_train, 784) float32
        - 'X_val_flat'     : (N_val, 784) float32
        - 'X_test_flat'    : (10000, 784) float32
        - 'X_train_cnn'    : (N_train, 28, 28, 1) float32
        - 'X_val_cnn'      : (N_val, 28, 28, 1) float32
        - 'X_test_cnn'     : (10000, 28, 28, 1) float32
        - 'y_train'        : (N_train,) int labels
        - 'y_val'          : (N_val,) int labels
        - 'y_test'         : (10000,) int labels
        - 'y_train_ohe'    : (N_train, 10) one-hot
        - 'y_val_ohe'      : (N_val, 10) one-hot
        - 'y_test_ohe'     : (10000, 10) one-hot
    """
    logger.info("Starting full preprocessing pipeline...")

    # Step 1: Normalize
    X_train_norm = normalize_images(X_train_raw)
    X_test_norm = normalize_images(X_test_raw)

    # Step 2: Train/Validation Split (on 2D normalized images)
    X_train_2d, X_val_2d, y_train, y_val = split_data(
        X_train_norm, y_train_raw, validation_split, random_state
    )

    # Step 3: CNN reshape
    X_train_cnn = reshape_for_cnn(X_train_2d)
    X_val_cnn = reshape_for_cnn(X_val_2d)
    X_test_cnn = reshape_for_cnn(X_test_norm)

    # Step 4: Flatten for sklearn
    X_train_flat = flatten_images(X_train_2d)
    X_val_flat = flatten_images(X_val_2d)
    X_test_flat = flatten_images(X_test_norm)

    # Step 5: One-hot encode
    y_train_ohe = one_hot_encode(y_train)
    y_val_ohe = one_hot_encode(y_val)
    y_test_ohe = one_hot_encode(y_test_raw)

    data = {
        # Flat versions (sklearn)
        "X_train_flat": X_train_flat,
        "X_val_flat": X_val_flat,
        "X_test_flat": X_test_flat,
        # CNN versions (keras)
        "X_train_cnn": X_train_cnn,
        "X_val_cnn": X_val_cnn,
        "X_test_cnn": X_test_cnn,
        # Labels (integer)
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test_raw,
        # Labels (one-hot)
        "y_train_ohe": y_train_ohe,
        "y_val_ohe": y_val_ohe,
        "y_test_ohe": y_test_ohe,
    }

    logger.info("Preprocessing pipeline complete.")
    logger.info("  X_train_flat : %s", X_train_flat.shape)
    logger.info("  X_train_cnn  : %s", X_train_cnn.shape)
    logger.info("  y_train      : %s (classes: %s)", y_train.shape, np.unique(y_train))

    return data


# ---------------------------------------------------------------------------
# EDA Visualization Functions
# ---------------------------------------------------------------------------

def plot_pixel_heatmap(
    X_train: np.ndarray,
    y_train: np.ndarray,
    digit: int = 5,
    save_path: Optional[str] = None,
) -> None:
    """
    Plot a heatmap of the average pixel intensities for a given digit class.

    Parameters
    ----------
    X_train : np.ndarray
        Training images (N, 28, 28), normalized or raw.
    y_train : np.ndarray
        Training labels.
    digit : int
        Digit class to visualize (0-9).
    save_path : Optional[str]
        File path to save the figure.
    """
    mask = y_train == digit
    avg_img = X_train[mask].mean(axis=0)
    if avg_img.ndim == 3:
        avg_img = avg_img[:, :, 0]

    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        avg_img,
        ax=ax,
        cmap="YlOrRd",
        annot=False,
        linewidths=0.0,
        xticklabels=False,
        yticklabels=False,
        cbar_kws={"label": "Average Pixel Intensity"},
    )
    ax.set_title(
        f"Pixel Intensity Heatmap — Digit '{digit}'\n"
        f"(Average over {mask.sum():,} samples)",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Saved heatmap to %s", save_path)
    plt.show()


def plot_all_class_heatmaps(
    X_train: np.ndarray,
    y_train: np.ndarray,
    save_path: Optional[str] = None,
) -> None:
    """
    Plot average pixel intensity heatmaps for all 10 digit classes.

    Parameters
    ----------
    X_train : np.ndarray
        Training images.
    y_train : np.ndarray
        Training labels.
    save_path : Optional[str]
        Path to save figure.
    """
    fig, axes = plt.subplots(2, 5, figsize=(18, 8))
    fig.suptitle(
        "Average Pixel Intensity Heatmaps — All Digit Classes",
        fontsize=16,
        fontweight="bold",
    )

    for digit, ax in zip(range(10), axes.flat):
        mask = y_train == digit
        avg_img = X_train[mask].mean(axis=0)
        if avg_img.ndim == 3:
            avg_img = avg_img[:, :, 0]

        im = ax.imshow(avg_img, cmap="inferno", interpolation="nearest", vmin=0, vmax=1 if avg_img.max() <= 1 else 255)
        ax.set_title(f"Digit {digit} (n={mask.sum():,})", fontsize=10, fontweight="bold")
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Saved all-class heatmaps to %s", save_path)
    plt.show()


def plot_variance_map(
    X_train: np.ndarray,
    y_train: np.ndarray,
    save_path: Optional[str] = None,
) -> None:
    """
    Plot pixel variance maps to identify high-variability regions.

    High variance pixels are the most informative features for classification.

    Parameters
    ----------
    X_train : np.ndarray
        Training images (N, 28, 28) or (N, 28, 28, 1).
    y_train : np.ndarray
        Training labels.
    save_path : Optional[str]
        Path to save figure.
    """
    fig, axes = plt.subplots(2, 5, figsize=(18, 8))
    fig.suptitle(
        "Pixel Variance Maps — Per Digit Class\n"
        "(Higher variance = More discriminative Feature)",
        fontsize=14,
        fontweight="bold",
    )

    for digit, ax in zip(range(10), axes.flat):
        mask = y_train == digit
        class_images = X_train[mask]
        if class_images.ndim == 4:
            class_images = class_images[:, :, :, 0]

        var_map = class_images.var(axis=0)
        im = ax.imshow(var_map, cmap="plasma", interpolation="nearest")
        ax.set_title(f"Digit {digit}", fontsize=10, fontweight="bold")
        ax.axis("off")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Saved variance map to %s", save_path)
    plt.show()


def plot_pixel_density_analysis(
    X_train: np.ndarray,
    y_train: np.ndarray,
    save_path: Optional[str] = None,
) -> None:
    """
    Plot per-class pixel density (fraction of non-zero pixels).

    Parameters
    ----------
    X_train : np.ndarray
        Training images (N, 28, 28), normalized.
    y_train : np.ndarray
        Training labels.
    save_path : Optional[str]
        Path to save figure.
    """
    threshold = 0.1  # Pixel above this value is considered "ink"

    densities = []
    for digit in range(10):
        mask = y_train == digit
        class_imgs = X_train[mask]
        if class_imgs.ndim == 4:
            class_imgs = class_imgs[:, :, :, 0]
        # Fraction of pixels above threshold per image
        per_image_density = (class_imgs > threshold).sum(axis=(1, 2)) / (28 * 28)
        densities.append(per_image_density)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle("Pixel Density Analysis per Digit Class", fontsize=16, fontweight="bold")

    # Boxplot
    axes[0].boxplot(densities, labels=[str(d) for d in range(10)], patch_artist=True,
                    boxprops=dict(facecolor="lightblue", color="navy"),
                    medianprops=dict(color="red", linewidth=2))
    axes[0].set_title("Ink Density Distribution (Box Plot)", fontsize=13)
    axes[0].set_xlabel("Digit Class", fontsize=11)
    axes[0].set_ylabel(f"Fraction of Pixels > {threshold}", fontsize=11)
    axes[0].grid(axis="y", alpha=0.4)

    # Violin plot
    axes[1].violinplot(densities, positions=range(10), showmedians=True)
    axes[1].set_title("Ink Density Distribution (Violin Plot)", fontsize=13)
    axes[1].set_xlabel("Digit Class", fontsize=11)
    axes[1].set_ylabel(f"Fraction of Pixels > {threshold}", fontsize=11)
    axes[1].set_xticks(range(10))
    axes[1].grid(axis="y", alpha=0.4)

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Saved pixel density analysis to %s", save_path)
    plt.show()


def plot_correlation_heatmap(
    X_train: np.ndarray,
    n_samples: int = 5000,
    save_path: Optional[str] = None,
) -> None:
    """
    Plot correlation heatmap of a subset of pixel features.

    Uses PCA-reduced pixel space to make correlation matrix tractable.
    Visualizes the first 20x20 pixel positions only.

    Parameters
    ----------
    X_train : np.ndarray
        Training images (N, 28, 28) or flattened.
    n_samples : int
        Number of samples to use for correlation computation.
    save_path : Optional[str]
        Path to save figure.
    """
    if X_train.ndim > 2:
        X_flat = X_train[:n_samples].reshape(n_samples, -1)
    else:
        X_flat = X_train[:n_samples]

    # Use central 14x14 pixels (most informative)
    img_size = 28
    center_start = 7
    center_end = 21
    # Reconstruct 2D and take center
    X_2d = X_flat.reshape(n_samples, img_size, img_size)
    X_center = X_2d[:, center_start:center_end, center_start:center_end].reshape(n_samples, -1)

    df = pd.DataFrame(X_center)
    corr_matrix = df.corr()

    fig, ax = plt.subplots(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
    sns.heatmap(
        corr_matrix,
        ax=ax,
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0,
        square=True,
        cbar_kws={"shrink": 0.8, "label": "Pearson Correlation"},
        xticklabels=False,
        yticklabels=False,
    )
    ax.set_title(
        f"Pixel Correlation Heatmap\n(Central 14×14 region, n={n_samples:,} samples)",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Saved correlation heatmap to %s", save_path)
    plt.show()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from data_loader import load_mnist

    X_train_raw, y_train_raw, X_test_raw, y_test_raw = load_mnist()
    data = preprocess_pipeline(X_train_raw, y_train_raw, X_test_raw, y_test_raw)

    print("Preprocessing Results:")
    for k, v in data.items():
        print(f"  {k:20s}: shape={v.shape}, dtype={v.dtype}")

    plot_all_class_heatmaps(data["X_train_cnn"][:, :, :, 0], data["y_train"])
    plot_variance_map(data["X_train_cnn"], data["y_train"])
    plot_pixel_density_analysis(data["X_train_cnn"], data["y_train"])
    plot_correlation_heatmap(data["X_train_flat"])
