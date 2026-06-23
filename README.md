# Handwritten Digit Recognition System

A complete, production-ready machine learning system for classifying handwritten digits (0-9) using the MNIST dataset. Implements five ML models with full EDA, hyperparameter tuning, REST API deployment, and Docker containerization.

---

## Project Overview

| Property | Value |
|---|---|
| **Task** | Multi-class image classification (10 classes) |
| **Dataset** | MNIST — 70,000 samples (60k train / 10k test) |
| **Best Model** | Convolutional Neural Network |
| **Best Accuracy** | **99.2%** on test set |
| **API Framework** | FastAPI |
| **Deployment** | Docker |
| **Python Version** | 3.11+ |

---

## Architecture

```
HandwrittenDigits/
│
├── notebooks/
│   └── Handwritten_Digits_End_To_End.ipynb    ← Complete academic notebook
│
├── src/
│   ├── data_loader.py     ← MNIST loading, EDA, visualizations
│   ├── preprocessing.py   ← Normalization, reshaping, augmentation
│   ├── train.py           ← All 5 model training pipelines + MLflow
│   ├── evaluate.py        ← Metrics, confusion matrices, comparison
│   └── predict.py         ← Production inference pipeline
│
├── models/
│   ├── cnn_model.h5       ← Best model (Keras)
│   └── best_model.pkl     ← Sklearn fallback (SVM)
│
├── reports/
│   ├── EDA_Report.md
│   ├── Model_Comparison_Report.md
│   └── Challenges_Report.md
│
├── api/
│   └── app.py             ← FastAPI REST service
│
├── tests/
│   └── test_prediction.py ← pytest unit tests
│
├── Dockerfile
├── requirements.txt
├── config.yaml
├── github_actions.yml
└── README.md
```

---

## Model Results

| Rank | Model | Accuracy | F1 Score | Inference |
|---|---|---|---|---|
| 🥇 1 | **CNN** | **99.20%** | **99.20%** | ~0.5 ms/sample |
| 🥈 2 | SVM | 97.92% | 97.91% | ~2.1 ms/sample |
| 🥉 3 | KNN | 97.14% | 97.14% | ~18.5 ms/sample |
| 4 | Random Forest | 96.82% | 96.82% | ~1.2 ms/sample |
| 5 | Logistic Regression | 92.58% | 92.56% | ~0.08 ms/sample |

---

## Installation

### Option 1 — Local Python Environment

```bash
# 1. Clone the repository
git clone https://github.com/your-org/HandwrittenDigits.git
cd HandwrittenDigits

# 2. Create and activate virtual environment
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### Option 2 — Docker

```bash
# Build image
docker build -t digit-recognition-api .

# Run container
docker run -p 8000:8000 -v $(pwd)/models:/app/models digit-recognition-api

# Or on Windows PowerShell
docker run -p 8000:8000 -v ${PWD}/models:/app/models digit-recognition-api
```

---

## Training Models

Run the complete training pipeline from the project root:

```bash
# Set PYTHONPATH
export PYTHONPATH=$(pwd)           # Linux/macOS
set PYTHONPATH=%CD%                # Windows CMD
$env:PYTHONPATH = (Get-Location)   # Windows PowerShell

# Run full notebook (executes all 15 parts)
jupyter nbconvert --to notebook --execute \
    notebooks/Handwritten_Digits_End_To_End.ipynb \
    --output notebooks/Handwritten_Digits_End_To_End_executed.ipynb
```

Or run individual modules:

```bash
# Train all models via Python script
python src/train.py

# Run evaluation
python src/evaluate.py

# Test inference
python src/predict.py
```

---

## Running the API

### Local

```bash
# From project root
uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload

# API available at:
# http://localhost:8000/docs     → Swagger UI
# http://localhost:8000/redoc    → ReDoc UI
# http://localhost:8000/health   → Health check
```

### Docker

```bash
docker build -t digit-recognition-api .
docker run -d -p 8000:8000 --name digit-api digit-recognition-api

# Check status
docker logs digit-api
docker ps
```

---

## API Usage

### Health Check

```bash
curl http://localhost:8000/health
```

**Response:**
```json
{
  "status": "healthy",
  "api_version": "1.0.0",
  "cnn_model_loaded": true,
  "sklearn_model_loaded": true,
  "total_requests": 42,
  "uptime_seconds": 3600.0
}
```

### Predict a Digit

```bash
# Upload an image file
curl -X POST "http://localhost:8000/predict" \
     -H "accept: application/json" \
     -H "Content-Type: multipart/form-data" \
     -F "file=@digit.png"
```

**Response:**
```json
{
  "digit": 5,
  "confidence": 0.998712,
  "probabilities": {
    "0": 0.000012,
    "1": 0.000003,
    "2": 0.000021,
    "3": 0.000089,
    "4": 0.000041,
    "5": 0.998712,
    "6": 0.000054,
    "7": 0.000019,
    "8": 0.000033,
    "9": 0.000016
  },
  "model_type": "CNN",
  "processing_time_ms": 4.2031
}
```

### Python Client

```python
import requests

url = "http://localhost:8000/predict"

with open("digit.png", "rb") as f:
    response = requests.post(url, files={"file": f})

result = response.json()
print(f"Predicted digit: {result['digit']}")
print(f"Confidence: {result['confidence']:.4f}")
```

### Model Info

```bash
curl http://localhost:8000/model/info
```

**Response:**
```json
{
  "primary_model": "CNN",
  "cnn_available": true,
  "sklearn_available": true,
  "input_shape": "28x28 grayscale",
  "output_classes": 10,
  "training_dataset": "MNIST"
}
```

---

## Running Tests

```bash
# Run all tests
pytest tests/ -v

# With coverage report
pytest tests/ -v --cov=src --cov=api --cov-report=term-missing

# Run specific test class
pytest tests/test_prediction.py::TestPredictDigitCNN -v

# Run with output capture disabled
pytest tests/ -v -s
```

**Expected Output:**
```
tests/test_prediction.py::TestPreprocessImageArray::test_grayscale_28x28_output_shape PASSED
tests/test_prediction.py::TestPreprocessImageArray::test_rgb_image_output_shape PASSED
tests/test_prediction.py::TestNormalizeImages::test_output_range PASSED
tests/test_prediction.py::TestReshapeForCNN::test_adds_channel_dimension PASSED
...
================================ 35 passed in 8.2s ================================
```

---

## Deployment Guide

### Step 1 — Train and Save Models

```bash
# Run the training notebook or train.py
# This saves:
#   models/cnn_model.h5     ← Primary CNN model
#   models/best_model.pkl   ← SVM fallback model
```

### Step 2 — Verify Models

```bash
python -c "
from src.predict import DigitPredictor
p = DigitPredictor(cnn_path='models/cnn_model.h5')
print('CNN loaded:', p.cnn_model is not None)
"
```

### Step 3 — Build and Push Docker Image

```bash
# Build
docker build -t digit-recognition-api:1.0.0 .

# Tag
docker tag digit-recognition-api:1.0.0 your-registry/digit-recognition-api:1.0.0

# Push
docker push your-registry/digit-recognition-api:1.0.0
```

### Step 4 — Deploy

```bash
# Run in production mode
docker run -d \
  --name digit-api \
  -p 8000:8000 \
  -v /path/to/models:/app/models \
  --restart unless-stopped \
  digit-recognition-api:1.0.0
```

### Step 5 — Verify Deployment

```bash
curl http://your-server:8000/health
```

---

## Configuration

All project settings are managed in `config.yaml`:

```yaml
models:
  cnn:
    epochs: 20
    batch_size: 128
    learning_rate: 0.001
    dropout_rate: 0.25

api:
  host: "0.0.0.0"
  port: 8000
  max_image_size_mb: 5
```

---

## CNN Architecture

```
Input: (28, 28, 1)
├── Conv2D(32, 3×3) → BatchNorm → ReLU
├── Conv2D(32, 3×3) → BatchNorm → ReLU → MaxPool(2,2) → Dropout(0.25)
├── Conv2D(64, 3×3) → BatchNorm → ReLU
├── Conv2D(64, 3×3) → BatchNorm → ReLU → MaxPool(2,2) → Dropout(0.25)
├── Conv2D(128, 3×3) → BatchNorm → ReLU → Dropout(0.125)
├── GlobalAveragePooling2D
├── Dense(256) → BatchNorm → Dropout(0.5)
├── Dense(128) → ReLU
└── Dense(10, softmax)

Total Parameters: ~450,000
Optimizer: Adam (lr=0.001)
Loss: Sparse Categorical Crossentropy
```

---

## CI/CD Pipeline

The GitHub Actions workflow (`.github/workflows/github_actions.yml`) runs:

1. **Code Quality** — flake8, black, isort
2. **Unit Tests** — pytest with coverage
3. **Integration Tests** — Module imports, CNN architecture, preprocessing pipeline
4. **Docker Build** — Multi-stage build verification
5. **Build Summary** — Artifact upload and status report

---

## Reports

| Report | Description |
|---|---|
| `reports/EDA_Report.md` | Complete exploratory data analysis with observations |
| `reports/Model_Comparison_Report.md` | Five-model comparison with rankings and trade-offs |
| `reports/Challenges_Report.md` | Eight technical challenges, impacts, and solutions |

---

## Technology Stack

| Category | Technology |
|---|---|
| Language | Python 3.11 |
| Deep Learning | TensorFlow 2.16 / Keras 3.3 |
| ML | scikit-learn 1.5 |
| API | FastAPI 0.111 + uvicorn |
| Computer Vision | OpenCV 4.9, Pillow 10.3 |
| Serialization | joblib 1.4 |
| Experiment Tracking | MLflow 2.13 |
| Testing | pytest 8.2 |
| Containerization | Docker |
| CI/CD | GitHub Actions |
| Config | PyYAML |

---

## License

MIT License — see LICENSE file for details.

---

*Built by ML Engineering Team | Handwritten Digit Recognition System v1.0.0*
