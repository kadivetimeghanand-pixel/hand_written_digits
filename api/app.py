"""
app.py
======
FastAPI Production REST API for Handwritten Digit Recognition.

Endpoints:
    GET  /           → Health check & API info
    GET  /health     → Detailed health status
    POST /predict    → Predict digit from uploaded image
    GET  /model/info → Model metadata

Features:
    - Async image prediction
    - Input validation (file type, size)
    - Structured JSON responses
    - Detailed error handling
    - Request logging
    - OpenAPI documentation at /docs

Author: ML Engineering Team
Version: 1.0.0
"""

import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from typing import Dict, Optional

import numpy as np
import uvicorn
import yaml
from fastapi import FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.predict import DigitPredictor

# ---------------------------------------------------------------------------
# Logging Configuration
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def load_config(config_path: str = "config.yaml") -> Dict:
    """Load YAML configuration."""
    config_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "config.yaml",
    )
    try:
        with open(config_path, "r") as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        logger.warning("config.yaml not found, using defaults.")
        return {
            "api": {"max_image_size_mb": 5, "allowed_extensions": ["png", "jpg", "jpeg", "bmp", "gif"]},
            "paths": {"cnn_model_h5": "models/cnn_model.h5", "best_model_pkl": "models/best_model.pkl"},
        }


CONFIG = load_config()
API_CONFIG = CONFIG.get("api", {})
PATHS_CONFIG = CONFIG.get("paths", {})

MAX_FILE_SIZE_MB = API_CONFIG.get("max_image_size_mb", 5)
ALLOWED_EXTENSIONS = set(API_CONFIG.get("allowed_extensions", ["png", "jpg", "jpeg", "bmp", "gif"]))

# Resolve model paths relative to project root
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CNN_MODEL_PATH = os.path.join(PROJECT_ROOT, PATHS_CONFIG.get("cnn_model_h5", "models/cnn_model.h5"))
SKLEARN_MODEL_PATH = os.path.join(PROJECT_ROOT, PATHS_CONFIG.get("best_model_pkl", "models/best_model.pkl"))


# ---------------------------------------------------------------------------
# Global State
# ---------------------------------------------------------------------------

_predictor: Optional[DigitPredictor] = None
_model_loaded_at: Optional[float] = None
_request_count: int = 0


# ---------------------------------------------------------------------------
# Lifespan (Model Loading at Startup)
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager — loads models at startup."""
    global _predictor, _model_loaded_at
    logger.info("Starting Handwritten Digit Recognition API...")

    cnn_path = CNN_MODEL_PATH if os.path.exists(CNN_MODEL_PATH) else None
    sklearn_path = SKLEARN_MODEL_PATH if os.path.exists(SKLEARN_MODEL_PATH) else None

    if cnn_path:
        logger.info("Loading CNN model from: %s", cnn_path)
    else:
        logger.warning("CNN model not found at %s — sklearn fallback will be used if available.", CNN_MODEL_PATH)

    _predictor = DigitPredictor(
        cnn_path=cnn_path,
        sklearn_path=sklearn_path,
        primary="cnn",
    )
    _model_loaded_at = time.time()

    if _predictor.cnn_model is not None:
        logger.info("CNN model loaded successfully.")
    elif _predictor.sklearn_model is not None:
        logger.info("Sklearn model loaded (CNN not available).")
    else:
        logger.error("No models loaded. /predict endpoint will return 503.")

    yield

    logger.info("Shutting down API...")


# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Handwritten Digit Recognition API",
    description=(
        "Production REST API for classifying handwritten digits (0-9) using "
        "a trained Convolutional Neural Network. Built on MNIST dataset with "
        "99%+ accuracy."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)

# CORS Middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request Logging Middleware
# ---------------------------------------------------------------------------

@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log all incoming requests and their processing time."""
    global _request_count
    _request_count += 1
    start = time.perf_counter()
    response = await call_next(request)
    duration_ms = (time.perf_counter() - start) * 1000
    logger.info(
        "[%d] %s %s → %d (%.2fms)",
        _request_count,
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
    )
    return response


# ---------------------------------------------------------------------------
# Response Models (Pydantic)
# ---------------------------------------------------------------------------

class PredictionResponse(BaseModel):
    """Prediction response schema."""

    digit: int = Field(
        ...,
        ge=0,
        le=9,
        description="Predicted digit class (0-9)",
        example=5,
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Model confidence score (0.0 to 1.0)",
        example=0.9987,
    )
    probabilities: Dict[str, float] = Field(
        default_factory=dict,
        description="Softmax probability for each class (0-9)",
    )
    model_type: str = Field(
        ...,
        description="Model used for prediction",
        example="CNN",
    )
    processing_time_ms: float = Field(
        ...,
        description="Inference processing time in milliseconds",
        example=12.34,
    )


class HealthResponse(BaseModel):
    """Health check response schema."""

    status: str = Field(..., example="healthy")
    api_version: str = Field(..., example="1.0.0")
    cnn_model_loaded: bool
    sklearn_model_loaded: bool
    total_requests: int
    uptime_seconds: Optional[float]


class ModelInfoResponse(BaseModel):
    """Model information response schema."""

    primary_model: str
    cnn_available: bool
    sklearn_available: bool
    input_shape: str = "28x28 grayscale"
    output_classes: int = 10
    training_dataset: str = "MNIST"
    target_accuracy: str = "99%+"


class ErrorResponse(BaseModel):
    """Error response schema."""

    error: str
    detail: str
    status_code: int


# ---------------------------------------------------------------------------
# Validation Helpers
# ---------------------------------------------------------------------------

def validate_image_file(file: UploadFile) -> None:
    """
    Validate uploaded image file.

    Parameters
    ----------
    file : UploadFile
        FastAPI UploadFile object.

    Raises
    ------
    HTTPException
        If file extension is not allowed or file has no content type.
    """
    if file.filename is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No filename provided.",
        )

    ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                f"Unsupported file type: '.{ext}'. "
                f"Allowed extensions: {sorted(ALLOWED_EXTENSIONS)}"
            ),
        )


async def read_and_validate_image(file: UploadFile) -> bytes:
    """
    Read and validate image file content.

    Parameters
    ----------
    file : UploadFile
        FastAPI UploadFile object.

    Returns
    -------
    bytes
        Raw image bytes.

    Raises
    ------
    HTTPException
        If file is too large or content is empty.
    """
    contents = await file.read()
    if not contents:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )
    size_mb = len(contents) / (1024 ** 2)
    if size_mb > MAX_FILE_SIZE_MB:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File too large: {size_mb:.2f}MB. Max allowed: {MAX_FILE_SIZE_MB}MB.",
        )
    return contents


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", tags=["Root"])
async def root() -> Dict:
    """Root endpoint — API overview."""
    return {
        "message": "Handwritten Digit Recognition API",
        "version": "1.0.0",
        "description": "POST an image to /predict to classify a handwritten digit (0-9)",
        "docs": "/docs",
        "health": "/health",
        "predict": "POST /predict",
    }


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check() -> HealthResponse:
    """
    Detailed health check endpoint.

    Returns model availability, uptime, and request statistics.
    """
    uptime = time.time() - _model_loaded_at if _model_loaded_at else None
    return HealthResponse(
        status="healthy" if (_predictor and (_predictor.cnn_model or _predictor.sklearn_model)) else "degraded",
        api_version="1.0.0",
        cnn_model_loaded=bool(_predictor and _predictor.cnn_model is not None),
        sklearn_model_loaded=bool(_predictor and _predictor.sklearn_model is not None),
        total_requests=_request_count,
        uptime_seconds=round(uptime, 2) if uptime else None,
    )


@app.get("/model/info", response_model=ModelInfoResponse, tags=["Model"])
async def model_info() -> ModelInfoResponse:
    """Get metadata about the loaded models."""
    primary = "CNN" if (_predictor and _predictor.cnn_model is not None) else "sklearn"
    return ModelInfoResponse(
        primary_model=primary,
        cnn_available=bool(_predictor and _predictor.cnn_model is not None),
        sklearn_available=bool(_predictor and _predictor.sklearn_model is not None),
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    status_code=status.HTTP_200_OK,
    summary="Predict Handwritten Digit",
    description=(
        "Upload a grayscale or color image of a handwritten digit. "
        "The API returns the predicted digit (0-9) and confidence score."
    ),
    tags=["Prediction"],
    responses={
        200: {"description": "Successful prediction"},
        400: {"description": "Invalid file or request"},
        415: {"description": "Unsupported media type"},
        503: {"description": "Model not available"},
    },
)
async def predict(
    file: UploadFile = File(..., description="Image file containing a handwritten digit"),
) -> PredictionResponse:
    """
    Predict the digit in an uploaded handwritten image.

    **Accepts:** PNG, JPG, JPEG, BMP, GIF
    **Returns:**
    - `digit`: Predicted digit (0-9)
    - `confidence`: Model confidence (0.0-1.0)
    - `probabilities`: Probability for each digit class
    - `model_type`: Model used for inference
    - `processing_time_ms`: Processing time

    **Example curl:**
    ```bash
    curl -X POST "http://localhost:8000/predict"
         -H "accept: application/json"
         -H "Content-Type: multipart/form-data"
         -F "file=@digit.png"
    ```
    """
    # Check model availability
    if _predictor is None or (
        _predictor.cnn_model is None and _predictor.sklearn_model is None
    ):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No models are loaded. Please ensure model files exist and restart the API.",
        )

    # Validate file
    validate_image_file(file)
    image_bytes = await read_and_validate_image(file)

    # Run inference
    try:
        start_time = time.perf_counter()
        result = _predictor.predict_from_bytes(image_bytes)
        processing_time_ms = (time.perf_counter() - start_time) * 1000

        logger.info(
            "Prediction: digit=%d, confidence=%.4f, time=%.2fms, file=%s",
            result["digit"],
            result["confidence"],
            processing_time_ms,
            file.filename,
        )

        return PredictionResponse(
            digit=result["digit"],
            confidence=result["confidence"],
            probabilities=result.get("probabilities", {}),
            model_type=result["model_type"],
            processing_time_ms=round(processing_time_ms, 4),
        )

    except ValueError as ve:
        logger.warning("Prediction failed (invalid input): %s", ve)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Image processing failed: {str(ve)}",
        ) from ve
    except Exception as exc:
        logger.error("Unexpected error during prediction: %s", exc, exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal server error during prediction.",
        ) from exc


# ---------------------------------------------------------------------------
# Custom Error Handlers
# ---------------------------------------------------------------------------

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    """Return structured JSON for HTTP errors."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": str(exc.__class__.__name__),
            "detail": exc.detail,
            "status_code": exc.status_code,
        },
    )


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Return structured JSON for unexpected errors."""
    logger.error("Unhandled exception: %s", exc, exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "error": "InternalServerError",
            "detail": "An unexpected error occurred.",
            "status_code": 500,
        },
    )


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info",
    )
