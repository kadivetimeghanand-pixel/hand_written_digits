"""
test_prediction.py
==================
Pytest unit tests for Handwritten Digit Recognition System.

Test Coverage:
    - Image preprocessing functions
    - Model loading (mocked)
    - Prediction output validation
    - FastAPI endpoint tests
    - Input validation tests
    - Edge case handling

Author: ML Engineering Team
Version: 1.0.0
"""

import io
import os
import sys
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image

# ---------------------------------------------------------------------------
# Setup path
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.predict import (
    DigitPredictor,
    preprocess_image_array,
    preprocess_image_bytes,
    predict_digit_cnn,
    predict_digit_sklearn,
)
from src.preprocessing import (
    flatten_images,
    normalize_images,
    one_hot_encode,
    reshape_for_cnn,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_grayscale_image() -> np.ndarray:
    """28×28 grayscale image simulating a handwritten digit."""
    img = np.zeros((28, 28), dtype=np.uint8)
    img[5:23, 12:16] = 200  # Vertical stroke (digit 1 like)
    return img


@pytest.fixture
def sample_rgb_image() -> np.ndarray:
    """28×28 RGB image."""
    img = np.zeros((28, 28, 3), dtype=np.uint8)
    img[5:23, 12:16, :] = 200
    return img


@pytest.fixture
def sample_rgba_image() -> np.ndarray:
    """28×28 RGBA image."""
    img = np.zeros((28, 28, 4), dtype=np.uint8)
    img[5:23, 12:16, :3] = 200
    img[:, :, 3] = 255  # Full alpha
    return img


@pytest.fixture
def sample_larger_image() -> np.ndarray:
    """128×128 grayscale image (needs resize)."""
    img = np.zeros((128, 128), dtype=np.uint8)
    img[20:100, 50:70] = 180
    return img


@pytest.fixture
def sample_png_bytes(sample_grayscale_image) -> bytes:
    """PNG bytes for a sample digit image."""
    pil_img = Image.fromarray(sample_grayscale_image, mode="L")
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def mock_cnn_model() -> MagicMock:
    """Mock Keras CNN model that returns fixed predictions."""
    model = MagicMock()
    probs = np.zeros((1, 10), dtype=np.float32)
    probs[0, 5] = 0.9987  # High confidence for digit 5
    probs[0, 3] = 0.0013
    model.predict.return_value = probs
    return model


@pytest.fixture
def mock_sklearn_model() -> MagicMock:
    """Mock sklearn model that returns fixed predictions."""
    model = MagicMock()
    model.predict.return_value = np.array([3])
    probs = np.zeros((1, 10), dtype=np.float32)
    probs[0, 3] = 0.9500
    model.predict_proba.return_value = probs
    return model


# ---------------------------------------------------------------------------
# Test: Image Preprocessing
# ---------------------------------------------------------------------------

class TestPreprocessImageArray:
    """Tests for preprocess_image_array function."""

    def test_grayscale_28x28_output_shape(self, sample_grayscale_image):
        """Grayscale 28×28 input → (1, 28, 28, 1) output."""
        result = preprocess_image_array(sample_grayscale_image)
        assert result.shape == (1, 28, 28, 1), f"Expected (1,28,28,1), got {result.shape}"

    def test_rgb_image_output_shape(self, sample_rgb_image):
        """RGB image converted to grayscale and reshaped correctly."""
        result = preprocess_image_array(sample_rgb_image)
        assert result.shape == (1, 28, 28, 1)

    def test_rgba_image_output_shape(self, sample_rgba_image):
        """RGBA image converted to grayscale and reshaped correctly."""
        result = preprocess_image_array(sample_rgba_image)
        assert result.shape == (1, 28, 28, 1)

    def test_larger_image_resized(self, sample_larger_image):
        """Larger image is resized to 28×28."""
        result = preprocess_image_array(sample_larger_image)
        assert result.shape == (1, 28, 28, 1)

    def test_output_dtype_float32(self, sample_grayscale_image):
        """Output must be float32."""
        result = preprocess_image_array(sample_grayscale_image)
        assert result.dtype == np.float32

    def test_output_range_0_to_1(self, sample_grayscale_image):
        """Pixel values must be in [0.0, 1.0]."""
        result = preprocess_image_array(sample_grayscale_image)
        assert result.min() >= 0.0, f"Min value {result.min()} < 0"
        assert result.max() <= 1.0, f"Max value {result.max()} > 1"

    def test_empty_array_raises(self):
        """Empty array raises ValueError."""
        with pytest.raises(ValueError, match="empty"):
            preprocess_image_array(np.array([]))

    def test_wrong_ndim_raises(self):
        """Array with wrong number of dimensions raises ValueError."""
        with pytest.raises(ValueError, match="Unexpected"):
            preprocess_image_array(np.zeros((28, 28, 28, 28), dtype=np.uint8))


class TestPreprocessImageBytes:
    """Tests for preprocess_image_bytes function."""

    def test_png_bytes_output_shape(self, sample_png_bytes):
        """PNG bytes produce correct output shape."""
        result = preprocess_image_bytes(sample_png_bytes)
        assert result.shape == (1, 28, 28, 1)

    def test_invalid_bytes_raises(self):
        """Invalid bytes raise ValueError."""
        with pytest.raises(ValueError):
            preprocess_image_bytes(b"not_an_image_at_all")

    def test_empty_bytes_raises(self):
        """Empty bytes raise ValueError."""
        with pytest.raises(ValueError):
            preprocess_image_bytes(b"")


# ---------------------------------------------------------------------------
# Test: Preprocessing Utilities
# ---------------------------------------------------------------------------

class TestNormalizeImages:
    """Tests for normalize_images function."""

    def test_output_range(self):
        """Output must be in [0.0, 1.0]."""
        X = np.array([[[0, 128, 255], [64, 192, 32]]], dtype=np.uint8)
        X = np.random.randint(0, 256, (100, 28, 28), dtype=np.uint8)
        result = normalize_images(X)
        assert result.min() >= 0.0
        assert result.max() <= 1.0

    def test_output_dtype(self):
        """Output dtype must be float32."""
        X = np.random.randint(0, 256, (10, 28, 28), dtype=np.uint8)
        result = normalize_images(X)
        assert result.dtype == np.float32

    def test_zero_maps_to_zero(self):
        """Pixel value 0 must map to 0.0."""
        X = np.zeros((5, 28, 28), dtype=np.uint8)
        result = normalize_images(X)
        assert result.max() == 0.0

    def test_255_maps_to_one(self):
        """Pixel value 255 must map to 1.0."""
        X = np.full((5, 28, 28), 255, dtype=np.uint8)
        result = normalize_images(X)
        assert np.isclose(result.min(), 1.0)

    def test_shape_preserved(self):
        """Output shape matches input shape."""
        X = np.random.randint(0, 256, (100, 28, 28), dtype=np.uint8)
        result = normalize_images(X)
        assert result.shape == X.shape


class TestReshapeForCNN:
    """Tests for reshape_for_cnn function."""

    def test_adds_channel_dimension(self):
        """3D array gets channel dimension added."""
        X = np.zeros((100, 28, 28), dtype=np.float32)
        result = reshape_for_cnn(X)
        assert result.shape == (100, 28, 28, 1)

    def test_4d_array_unchanged(self):
        """4D array is returned unchanged."""
        X = np.zeros((100, 28, 28, 1), dtype=np.float32)
        result = reshape_for_cnn(X)
        assert result.shape == (100, 28, 28, 1)

    def test_wrong_ndim_raises(self):
        """Wrong ndim raises ValueError."""
        with pytest.raises(ValueError):
            reshape_for_cnn(np.zeros((100, 784), dtype=np.float32))


class TestFlattenImages:
    """Tests for flatten_images function."""

    def test_3d_flattened_to_2d(self):
        """3D images flattened to (N, 784)."""
        X = np.zeros((100, 28, 28), dtype=np.float32)
        result = flatten_images(X)
        assert result.shape == (100, 784)

    def test_4d_flattened_to_2d(self):
        """4D images flattened to (N, 784)."""
        X = np.zeros((100, 28, 28, 1), dtype=np.float32)
        result = flatten_images(X)
        assert result.shape == (100, 784)


class TestOneHotEncode:
    """Tests for one_hot_encode function."""

    def test_output_shape(self):
        """Output shape is (N, num_classes)."""
        y = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
        result = one_hot_encode(y, num_classes=10)
        assert result.shape == (10, 10)

    def test_correct_encoding(self):
        """Label 5 → one-hot index 5 = 1, others = 0."""
        y = np.array([5])
        result = one_hot_encode(y, num_classes=10)
        expected = np.zeros((1, 10), dtype=np.float32)
        expected[0, 5] = 1.0
        np.testing.assert_array_equal(result, expected)

    def test_all_rows_sum_to_one(self):
        """Each one-hot row sums to 1."""
        y = np.array([0, 3, 7, 9, 2])
        result = one_hot_encode(y, num_classes=10)
        np.testing.assert_array_almost_equal(result.sum(axis=1), np.ones(5))


# ---------------------------------------------------------------------------
# Test: CNN Prediction
# ---------------------------------------------------------------------------

class TestPredictDigitCNN:
    """Tests for predict_digit_cnn function."""

    def test_output_keys(self, mock_cnn_model, sample_grayscale_image):
        """Output dict contains required keys."""
        preprocessed = preprocess_image_array(sample_grayscale_image)
        result = predict_digit_cnn(mock_cnn_model, preprocessed)
        assert "digit" in result
        assert "confidence" in result
        assert "probabilities" in result
        assert "model_type" in result

    def test_digit_is_int(self, mock_cnn_model, sample_grayscale_image):
        """Predicted digit is an integer."""
        preprocessed = preprocess_image_array(sample_grayscale_image)
        result = predict_digit_cnn(mock_cnn_model, preprocessed)
        assert isinstance(result["digit"], int)

    def test_digit_in_valid_range(self, mock_cnn_model, sample_grayscale_image):
        """Predicted digit is in [0, 9]."""
        preprocessed = preprocess_image_array(sample_grayscale_image)
        result = predict_digit_cnn(mock_cnn_model, preprocessed)
        assert 0 <= result["digit"] <= 9

    def test_confidence_in_range(self, mock_cnn_model, sample_grayscale_image):
        """Confidence is in [0.0, 1.0]."""
        preprocessed = preprocess_image_array(sample_grayscale_image)
        result = predict_digit_cnn(mock_cnn_model, preprocessed)
        assert 0.0 <= result["confidence"] <= 1.0

    def test_correct_prediction(self, mock_cnn_model, sample_grayscale_image):
        """Mock model predicts digit 5 with high confidence."""
        preprocessed = preprocess_image_array(sample_grayscale_image)
        result = predict_digit_cnn(mock_cnn_model, preprocessed)
        assert result["digit"] == 5
        assert result["confidence"] > 0.99

    def test_wrong_input_shape_raises(self, mock_cnn_model):
        """Wrong input shape raises ValueError."""
        wrong_input = np.zeros((1, 28, 28), dtype=np.float32)  # Missing channel dim
        with pytest.raises(ValueError):
            predict_digit_cnn(mock_cnn_model, wrong_input)

    def test_probabilities_have_10_classes(self, mock_cnn_model, sample_grayscale_image):
        """Probabilities dict has 10 entries."""
        preprocessed = preprocess_image_array(sample_grayscale_image)
        result = predict_digit_cnn(mock_cnn_model, preprocessed)
        assert len(result["probabilities"]) == 10

    def test_model_type_is_cnn(self, mock_cnn_model, sample_grayscale_image):
        """Model type is 'CNN'."""
        preprocessed = preprocess_image_array(sample_grayscale_image)
        result = predict_digit_cnn(mock_cnn_model, preprocessed)
        assert result["model_type"] == "CNN"


# ---------------------------------------------------------------------------
# Test: Sklearn Prediction
# ---------------------------------------------------------------------------

class TestPredictDigitSklearn:
    """Tests for predict_digit_sklearn function."""

    def test_output_keys(self, mock_sklearn_model, sample_grayscale_image):
        """Output dict has required keys."""
        preprocessed = preprocess_image_array(sample_grayscale_image)
        result = predict_digit_sklearn(mock_sklearn_model, preprocessed)
        assert "digit" in result
        assert "confidence" in result
        assert "model_type" in result

    def test_digit_in_valid_range(self, mock_sklearn_model, sample_grayscale_image):
        """Predicted digit in [0, 9]."""
        preprocessed = preprocess_image_array(sample_grayscale_image)
        result = predict_digit_sklearn(mock_sklearn_model, preprocessed)
        assert 0 <= result["digit"] <= 9

    def test_confidence_in_range(self, mock_sklearn_model, sample_grayscale_image):
        """Confidence in [0.0, 1.0]."""
        preprocessed = preprocess_image_array(sample_grayscale_image)
        result = predict_digit_sklearn(mock_sklearn_model, preprocessed)
        assert 0.0 <= result["confidence"] <= 1.0

    def test_correct_prediction(self, mock_sklearn_model, sample_grayscale_image):
        """Mock model predicts digit 3."""
        preprocessed = preprocess_image_array(sample_grayscale_image)
        result = predict_digit_sklearn(mock_sklearn_model, preprocessed)
        assert result["digit"] == 3


# ---------------------------------------------------------------------------
# Test: DigitPredictor Class
# ---------------------------------------------------------------------------

class TestDigitPredictor:
    """Tests for DigitPredictor class."""

    def test_init_no_models(self):
        """Predictor initializes without models (no error)."""
        predictor = DigitPredictor(cnn_path=None, sklearn_path=None)
        assert predictor.cnn_model is None
        assert predictor.sklearn_model is None

    def test_init_with_nonexistent_cnn_path(self):
        """Non-existent CNN path does not raise — logs warning."""
        predictor = DigitPredictor(cnn_path="/nonexistent/model.h5")
        assert predictor.cnn_model is None

    def test_predict_from_array_no_models_raises(self, sample_grayscale_image):
        """RuntimeError when no models loaded."""
        predictor = DigitPredictor()
        with pytest.raises(RuntimeError, match="No model available"):
            predictor.predict_from_array(sample_grayscale_image)

    def test_predict_from_bytes_no_models_raises(self, sample_png_bytes):
        """RuntimeError from bytes with no models."""
        predictor = DigitPredictor()
        with pytest.raises(RuntimeError, match="No model available"):
            predictor.predict_from_bytes(sample_png_bytes)

    def test_predict_from_array_with_cnn(self, mock_cnn_model, sample_grayscale_image):
        """Prediction succeeds with mocked CNN model."""
        predictor = DigitPredictor()
        predictor.cnn_model = mock_cnn_model
        predictor.primary_model_type = "cnn"

        result = predictor.predict_from_array(sample_grayscale_image)
        assert "digit" in result
        assert 0 <= result["digit"] <= 9

    def test_predict_from_bytes_with_cnn(self, mock_cnn_model, sample_png_bytes):
        """Bytes prediction succeeds with mocked CNN model."""
        predictor = DigitPredictor()
        predictor.cnn_model = mock_cnn_model
        predictor.primary_model_type = "cnn"

        result = predictor.predict_from_bytes(sample_png_bytes)
        assert "digit" in result
        assert 0 <= result["digit"] <= 9

    def test_predict_batch(self, mock_cnn_model, sample_grayscale_image):
        """Batch prediction returns list of results."""
        predictor = DigitPredictor()
        predictor.cnn_model = mock_cnn_model
        predictor.primary_model_type = "cnn"

        images = [sample_grayscale_image, sample_grayscale_image, sample_grayscale_image]
        results = predictor.predict_batch(images)
        assert isinstance(results, list)
        assert len(results) == 3
        for r in results:
            assert "digit" in r


# ---------------------------------------------------------------------------
# Test: FastAPI Endpoints
# ---------------------------------------------------------------------------

class TestFastAPIEndpoints:
    """Tests for FastAPI application endpoints."""

    @pytest.fixture
    def client(self):
        """Create test client with mocked predictor."""
        try:
            from fastapi.testclient import TestClient
            from api.app import app, _predictor
            import api.app as app_module

            # Create mock predictor
            mock_predictor = MagicMock(spec=DigitPredictor)
            mock_predictor.cnn_model = MagicMock()
            mock_predictor.sklearn_model = None

            probs = np.zeros((1, 10), dtype=np.float32)
            probs[0, 7] = 0.9980
            mock_predictor.cnn_model.predict.return_value = probs
            mock_predictor.predict_from_bytes.return_value = {
                "digit": 7,
                "confidence": 0.9980,
                "probabilities": {str(i): 0.0002 for i in range(10)},
                "model_type": "CNN",
            }

            # Patch the global predictor
            original_predictor = app_module._predictor
            app_module._predictor = mock_predictor
            app_module._model_loaded_at = 1234567890.0

            client = TestClient(app, raise_server_exceptions=False)
            yield client

            # Restore
            app_module._predictor = original_predictor
        except ImportError as e:
            pytest.skip(f"FastAPI test client not available: {e}")

    def test_root_endpoint(self, client):
        """GET / returns 200 and message."""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "message" in data

    def test_health_endpoint(self, client):
        """GET /health returns 200."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "api_version" in data

    def test_model_info_endpoint(self, client):
        """GET /model/info returns model metadata."""
        response = client.get("/model/info")
        assert response.status_code == 200
        data = response.json()
        assert "primary_model" in data
        assert data["output_classes"] == 10

    def test_predict_endpoint_valid_image(self, client, sample_png_bytes):
        """POST /predict with valid PNG returns prediction."""
        response = client.post(
            "/predict",
            files={"file": ("test_digit.png", sample_png_bytes, "image/png")},
        )
        assert response.status_code == 200
        data = response.json()
        assert "digit" in data
        assert "confidence" in data
        assert 0 <= data["digit"] <= 9
        assert 0.0 <= data["confidence"] <= 1.0

    def test_predict_endpoint_invalid_extension(self, client):
        """POST /predict with .txt file returns 415."""
        response = client.post(
            "/predict",
            files={"file": ("test.txt", b"not an image", "text/plain")},
        )
        assert response.status_code == 415

    def test_predict_endpoint_empty_file(self, client):
        """POST /predict with empty file returns 400."""
        response = client.post(
            "/predict",
            files={"file": ("empty.png", b"", "image/png")},
        )
        assert response.status_code == 400

    def test_predict_endpoint_no_file_returns_422(self, client):
        """POST /predict without file returns 422 (validation error)."""
        response = client.post("/predict")
        assert response.status_code == 422


# ---------------------------------------------------------------------------
# Test: Edge Cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    """Edge case tests."""

    def test_all_black_image(self):
        """All-black image preprocessed without error."""
        img = np.zeros((28, 28), dtype=np.uint8)
        result = preprocess_image_array(img)
        assert result.shape == (1, 28, 28, 1)
        # All black → stays black (or inverted if mean > 128)
        assert result.min() >= 0.0
        assert result.max() <= 1.0

    def test_all_white_image(self):
        """All-white image is inverted (white background = dark digit)."""
        img = np.full((28, 28), 255, dtype=np.uint8)
        result = preprocess_image_array(img)
        # Mean > 128 → inverted → all zeros
        assert result.max() == 0.0

    def test_single_pixel_image(self):
        """1×1 pixel image resized to 28×28."""
        img = np.array([[128]], dtype=np.uint8)
        result = preprocess_image_array(img)
        assert result.shape == (1, 28, 28, 1)

    def test_large_batch_normalization(self):
        """Large batch normalization preserves shape."""
        X = np.random.randint(0, 256, (10000, 28, 28), dtype=np.uint8)
        result = normalize_images(X)
        assert result.shape == (10000, 28, 28)
        assert result.dtype == np.float32

    def test_one_hot_encode_single_class(self):
        """Single class one-hot encoding."""
        y = np.array([0])
        result = one_hot_encode(y, num_classes=10)
        assert result[0, 0] == 1.0
        assert result[0, 1:].sum() == 0.0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short", "-q"])
