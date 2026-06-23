"""
predict.py
==========
Production inference pipeline for Handwritten Digit Recognition.

This module provides:
- Single image prediction
- Batch prediction
- Image preprocessing from file / numpy array / bytes
- Confidence scores
- Input validation

Author: ML Engineering Team
Version: 1.0.0
"""

import io
import logging
import os
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import joblib
import numpy as np
from PIL import Image
from tensorflow import keras

# ---------------------------------------------------------------------------
# Logger
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)

# Target image dimensions
IMG_SIZE = 28
NUM_CLASSES = 10
DIGIT_LABELS = list(range(10))


# ---------------------------------------------------------------------------
# Image Preprocessing
# ---------------------------------------------------------------------------

def preprocess_image_array(
    img_array: np.ndarray,
    target_size: int = IMG_SIZE,
) -> np.ndarray:
    """
    Preprocess a raw numpy image array for model inference.

    Steps:
    1. Convert to grayscale if RGB/RGBA
    2. Resize to target_size × target_size
    3. Normalize to [0, 1]
    4. Reshape to (1, 28, 28, 1) for CNN

    Parameters
    ----------
    img_array : np.ndarray
        Input image array. Can be grayscale (H, W), RGB (H, W, 3),
        or RGBA (H, W, 4).
    target_size : int
        Target image dimension (default: 28).

    Returns
    -------
    np.ndarray
        Preprocessed image of shape (1, 28, 28, 1), float32.

    Raises
    ------
    ValueError
        If input array has unexpected shape or values.
    """
    if img_array is None or img_array.size == 0:
        raise ValueError("Input image array is empty or None.")

    # Convert to grayscale
    if img_array.ndim == 3:
        if img_array.shape[2] == 4:  # RGBA
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2GRAY)
        elif img_array.shape[2] == 3:  # RGB
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
    elif img_array.ndim != 2:
        raise ValueError(f"Unexpected image shape: {img_array.shape}")

    # Resize
    if img_array.shape != (target_size, target_size):
        img_array = cv2.resize(
            img_array,
            (target_size, target_size),
            interpolation=cv2.INTER_AREA,
        )

    # Ensure correct orientation (dark digit on light background → invert if needed)
    # MNIST has white digits on black background
    if img_array.mean() > 128:  # Light background → invert
        img_array = 255 - img_array

    # Normalize to [0, 1]
    img_float = img_array.astype(np.float32) / 255.0

    # Reshape: (28, 28) → (1, 28, 28, 1)
    img_cnn = img_float.reshape(1, target_size, target_size, 1)

    return img_cnn


def preprocess_image_file(image_path: str) -> np.ndarray:
    """
    Load and preprocess an image from file path.

    Parameters
    ----------
    image_path : str
        Path to image file (PNG, JPG, BMP, etc.).

    Returns
    -------
    np.ndarray
        Preprocessed image of shape (1, 28, 28, 1), float32.

    Raises
    ------
    FileNotFoundError
        If image file does not exist.
    ValueError
        If image cannot be loaded.
    """
    if not os.path.isfile(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")

    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        # Try with PIL as fallback
        try:
            pil_img = Image.open(image_path).convert("L")
            img = np.array(pil_img)
        except Exception as e:
            raise ValueError(f"Could not load image from {image_path}: {e}") from e

    logger.debug("Loaded image from %s, shape: %s", image_path, img.shape)
    return preprocess_image_array(img)


def preprocess_image_bytes(image_bytes: bytes) -> np.ndarray:
    """
    Load and preprocess an image from raw bytes.

    Used for FastAPI file upload processing.

    Parameters
    ----------
    image_bytes : bytes
        Raw image bytes (from HTTP upload).

    Returns
    -------
    np.ndarray
        Preprocessed image of shape (1, 28, 28, 1), float32.

    Raises
    ------
    ValueError
        If bytes cannot be decoded as an image.
    """
    try:
        pil_img = Image.open(io.BytesIO(image_bytes)).convert("L")
        img_array = np.array(pil_img)
    except Exception as e:
        raise ValueError(f"Could not decode image bytes: {e}") from e

    return preprocess_image_array(img_array)


# ---------------------------------------------------------------------------
# Model Loading
# ---------------------------------------------------------------------------

def load_cnn_model(model_path: str) -> keras.Model:
    """
    Load a saved Keras CNN model.

    Parameters
    ----------
    model_path : str
        Path to the .h5 or SavedModel directory.

    Returns
    -------
    keras.Model
        Loaded Keras model.

    Raises
    ------
    FileNotFoundError
        If model file does not exist.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"CNN model not found at: {model_path}")

    model = keras.models.load_model(model_path)
    logger.info("CNN model loaded from %s", model_path)
    return model


def load_sklearn_model(model_path: str) -> Any:
    """
    Load a saved sklearn model using joblib.

    Parameters
    ----------
    model_path : str
        Path to .pkl file.

    Returns
    -------
    Any
        Loaded sklearn estimator.

    Raises
    ------
    FileNotFoundError
        If model file does not exist.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Sklearn model not found at: {model_path}")

    model = joblib.load(model_path)
    logger.info("Sklearn model loaded from %s", model_path)
    return model


# ---------------------------------------------------------------------------
# Prediction Functions
# ---------------------------------------------------------------------------

def predict_digit_cnn(
    model: keras.Model,
    img_array: np.ndarray,
) -> Dict:
    """
    Run inference using the CNN model on a preprocessed image.

    Parameters
    ----------
    model : keras.Model
        Loaded CNN model.
    img_array : np.ndarray
        Preprocessed image of shape (1, 28, 28, 1).

    Returns
    -------
    Dict
        {
            "digit": int,           # Predicted digit (0-9)
            "confidence": float,    # Confidence score [0.0 - 1.0]
            "probabilities": list,  # Softmax probabilities for all 10 classes
            "model_type": str
        }

    Example
    -------
    >>> result = predict_digit_cnn(model, img_array)
    >>> print(result["digit"], result["confidence"])
    5 0.9987
    """
    if img_array.shape != (1, 28, 28, 1):
        raise ValueError(f"Expected shape (1, 28, 28, 1), got {img_array.shape}")

    probs = model.predict(img_array, verbose=0)[0]  # shape: (10,)
    predicted_digit = int(np.argmax(probs))
    confidence = float(probs[predicted_digit])

    return {
        "digit": predicted_digit,
        "confidence": round(confidence, 6),
        "probabilities": {str(i): round(float(p), 6) for i, p in enumerate(probs)},
        "model_type": "CNN",
    }


def predict_digit_sklearn(
    model: Any,
    img_array: np.ndarray,
) -> Dict:
    """
    Run inference using a sklearn model on a preprocessed image.

    Parameters
    ----------
    model : Any
        Loaded sklearn estimator with predict_proba support.
    img_array : np.ndarray
        Preprocessed image of shape (1, 28, 28, 1).

    Returns
    -------
    Dict
        {
            "digit": int,
            "confidence": float,
            "probabilities": dict,
            "model_type": str
        }
    """
    # Flatten for sklearn: (1, 28, 28, 1) → (1, 784)
    X_flat = img_array.reshape(1, -1)
    predicted_digit = int(model.predict(X_flat)[0])

    confidence = 1.0
    probabilities = {}

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_flat)[0]
        confidence = float(probs[predicted_digit])
        probabilities = {str(i): round(float(p), 6) for i, p in enumerate(probs)}

    return {
        "digit": predicted_digit,
        "confidence": round(confidence, 6),
        "probabilities": probabilities,
        "model_type": type(model).__name__,
    }


# ---------------------------------------------------------------------------
# Unified Predictor Class
# ---------------------------------------------------------------------------

class DigitPredictor:
    """
    Production-ready inference class for digit recognition.

    Supports both CNN (primary) and sklearn (fallback) models.
    Handles image loading from file path, bytes, or numpy array.

    Attributes
    ----------
    cnn_model : keras.Model
        Loaded CNN model.
    sklearn_model : Any
        Loaded sklearn model (optional fallback).
    primary_model_type : str
        Primary model type ('cnn' or 'sklearn').

    Example
    -------
    >>> predictor = DigitPredictor(cnn_path="models/cnn_model.h5")
    >>> result = predictor.predict_from_file("digit.png")
    >>> print(result)
    {'digit': 5, 'confidence': 0.9987, ...}
    """

    def __init__(
        self,
        cnn_path: Optional[str] = None,
        sklearn_path: Optional[str] = None,
        primary: str = "cnn",
    ) -> None:
        """
        Initialize predictor with model paths.

        Parameters
        ----------
        cnn_path : Optional[str]
            Path to CNN model (.h5).
        sklearn_path : Optional[str]
            Path to sklearn model (.pkl).
        primary : str
            Primary model to use: 'cnn' or 'sklearn'.
        """
        self.cnn_model: Optional[keras.Model] = None
        self.sklearn_model: Optional[Any] = None
        self.primary_model_type = primary

        if cnn_path:
            try:
                self.cnn_model = load_cnn_model(cnn_path)
                logger.info("CNN model loaded for inference.")
            except FileNotFoundError:
                logger.warning("CNN model not found at %s", cnn_path)

        if sklearn_path:
            try:
                self.sklearn_model = load_sklearn_model(sklearn_path)
                logger.info("Sklearn model loaded for inference.")
            except FileNotFoundError:
                logger.warning("Sklearn model not found at %s", sklearn_path)

        if self.cnn_model is None and self.sklearn_model is None:
            logger.warning("No models loaded. Predictions will fail.")

    def predict_from_array(self, img_array: np.ndarray) -> Dict:
        """
        Predict digit from raw numpy image array.

        Parameters
        ----------
        img_array : np.ndarray
            Raw image array (any shape/channels).

        Returns
        -------
        Dict
            Prediction result with digit, confidence, probabilities.
        """
        preprocessed = preprocess_image_array(img_array)
        return self._run_inference(preprocessed)

    def predict_from_file(self, image_path: str) -> Dict:
        """
        Predict digit from image file.

        Parameters
        ----------
        image_path : str
            Path to image file.

        Returns
        -------
        Dict
            Prediction result.
        """
        preprocessed = preprocess_image_file(image_path)
        return self._run_inference(preprocessed)

    def predict_from_bytes(self, image_bytes: bytes) -> Dict:
        """
        Predict digit from raw image bytes.

        Parameters
        ----------
        image_bytes : bytes
            Raw image bytes from HTTP upload.

        Returns
        -------
        Dict
            Prediction result.
        """
        preprocessed = preprocess_image_bytes(image_bytes)
        return self._run_inference(preprocessed)

    def predict_batch(self, images: List[np.ndarray]) -> List[Dict]:
        """
        Predict digits for a batch of raw images.

        Parameters
        ----------
        images : List[np.ndarray]
            List of raw image arrays.

        Returns
        -------
        List[Dict]
            List of prediction results.
        """
        return [self.predict_from_array(img) for img in images]

    def _run_inference(self, preprocessed: np.ndarray) -> Dict:
        """
        Internal method to run inference on preprocessed image.

        Parameters
        ----------
        preprocessed : np.ndarray
            Preprocessed image of shape (1, 28, 28, 1).

        Returns
        -------
        Dict
            Prediction result.

        Raises
        ------
        RuntimeError
            If no model is available for inference.
        """
        if self.primary_model_type == "cnn" and self.cnn_model is not None:
            return predict_digit_cnn(self.cnn_model, preprocessed)
        elif self.sklearn_model is not None:
            return predict_digit_sklearn(self.sklearn_model, preprocessed)
        elif self.cnn_model is not None:
            return predict_digit_cnn(self.cnn_model, preprocessed)
        else:
            raise RuntimeError("No model available for inference. Load CNN or sklearn model first.")


# ---------------------------------------------------------------------------
# Main (Quick Test)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    print("predict.py — Testing DigitPredictor...")

    # Create a dummy MNIST-like image for testing
    dummy_img = np.zeros((28, 28), dtype=np.uint8)
    dummy_img[5:23, 10:18] = 200  # Simulate a vertical stroke (digit 1)

    # Test preprocessing
    processed = preprocess_image_array(dummy_img)
    print(f"Preprocessed shape: {processed.shape}")
    print(f"Value range: [{processed.min():.4f}, {processed.max():.4f}]")

    # Test predictor (only if models exist)
    cnn_path = "models/cnn_model.h5"
    sklearn_path = "models/best_model.pkl"

    predictor = DigitPredictor(
        cnn_path=cnn_path if os.path.exists(cnn_path) else None,
        sklearn_path=sklearn_path if os.path.exists(sklearn_path) else None,
    )

    if predictor.cnn_model or predictor.sklearn_model:
        result = predictor.predict_from_array(dummy_img)
        print(f"\nPrediction Result:")
        print(f"  Digit      : {result['digit']}")
        print(f"  Confidence : {result['confidence']:.4f}")
        print(f"  Model Type : {result['model_type']}")
    else:
        print("No trained models found. Train models first using train.py.")
