# 🚀 Getting Started Guide

## Handwritten Digit Recognition System

**Welcome!** This guide will help you set up and run the complete project in minutes.

---

## 📋 Prerequisites

- **Python 3.11+** installed ([Download Python](https://www.python.org/downloads/))
- **Git** installed (optional)
- **8 GB RAM** minimum
- **2 GB disk space** for dependencies and models
- **Windows OS** (scripts provided for Windows; adapt for Linux/Mac)

---

## ⚡ Quick Start (5 Minutes)

### Option 1: Automated Setup (Recommended)

```batch
cd d:\hand_written\HandwrittenDigits
QUICKSTART.bat
```

This will:
1. ✅ Check Python installation
2. ✅ Create virtual environment
3. ✅ Install all dependencies
4. ✅ Create required directories
5. ✅ Launch Jupyter Notebook

### Option 2: Manual Setup

```batch
# 1. Navigate to project
cd d:\hand_written\HandwrittenDigits

# 2. Create virtual environment
python -m venv venv

# 3. Activate environment
venv\Scripts\activate

# 4. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 5. Create directories
mkdir models logs
```

---

## 📓 Step 1: Train Models (30-60 minutes)

### Using Jupyter Notebook (Recommended)

```batch
jupyter notebook notebooks/Handwritten_Digits_End_To_End.ipynb
```

Then:
1. Click "Cell" → "Run All"
2. Wait for all cells to execute (~30-60 min depending on CPU/GPU)
3. Models will be saved to `models/` directory

**What happens during training:**
- Loads MNIST dataset (70,000 images)
- Performs complete EDA with visualizations
- Trains 5 models with hyperparameter tuning:
  - Logistic Regression (~30s)
  - K-Nearest Neighbors (~45s)
  - Random Forest (~3 min)
  - Support Vector Machine (~5 min)
  - Convolutional Neural Network (~4-20 min, depending on hardware)
- Evaluates all models on test set
- Generates comparison reports
- Saves best models

### Using Command Line

```batch
jupyter nbconvert --to notebook --execute ^
    notebooks/Handwritten_Digits_End_To_End.ipynb
```

---

## 🧪 Step 2: Run Tests (2 minutes)

```batch
# Activate environment first
venv\Scripts\activate

# Run tests
pytest tests/ -v
```

**Expected output:**
```
tests/test_prediction.py::TestPreprocessImageArray::test_grayscale_28x28_output_shape PASSED
tests/test_prediction.py::TestPreprocessImageArray::test_rgb_image_output_shape PASSED
...
================================ 35 passed in 8.2s ================================
```

---

## 🌐 Step 3: Start the API (1 minute)

```batch
# Set Python path
set PYTHONPATH=d:\hand_written\HandwrittenDigits

# Start API server
uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload
```

**API will be available at:**
- 📖 **API Docs:** http://localhost:8000/docs
- 🩺 **Health Check:** http://localhost:8000/health
- 🏠 **Root:** http://localhost:8000/

### Test the API

**Option A: Browser**
1. Open http://localhost:8000/docs
2. Click on "POST /predict" → "Try it out"
3. Upload a digit image
4. Click "Execute"
5. See prediction result

**Option B: Command Line**
```batch
curl -X POST "http://localhost:8000/predict" ^
     -H "accept: application/json" ^
     -H "Content-Type: multipart/form-data" ^
     -F "file=@test_digit.png"
```

**Option C: Python**
```python
import requests

url = "http://localhost:8000/predict"
with open("digit.png", "rb") as f:
    response = requests.post(url, files={"file": f})
    
result = response.json()
print(f"Predicted digit: {result['digit']}")
print(f"Confidence: {result['confidence']:.4f}")
```

---

## 🐳 Step 4: Docker Deployment (5 minutes)

### Build Docker Image

```batch
docker build -t digit-recognition-api .
```

### Run Container

```batch
docker run -d ^
    -p 8000:8000 ^
    -v %CD%\models:/app/models ^
    --name digit-api ^
    digit-recognition-api
```

### Check Status

```batch
# View logs
docker logs digit-api

# Test health endpoint
curl http://localhost:8000/health

# Stop container
docker stop digit-api

# Remove container
docker rm digit-api
```

---

## 📊 Project Structure Overview

```
HandwrittenDigits/
├── notebooks/
│   └── Handwritten_Digits_End_To_End.ipynb    ← Run this first
│
├── src/                                         ← Core ML code
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── api/
│   └── app.py                                   ← FastAPI service
│
├── models/                                      ← Trained models saved here
│   ├── cnn_model.h5                            (after training)
│   └── best_model.pkl                          (after training)
│
├── reports/                                     ← Documentation
│   ├── EDA_Report.md
│   ├── Model_Comparison_Report.md
│   └── Challenges_Report.md
│
├── tests/
│   └── test_prediction.py                      ← Unit tests
│
├── config.yaml                                  ← Configuration
├── requirements.txt                             ← Dependencies
├── Dockerfile                                   ← Docker config
└── README.md                                    ← Full documentation
```

---

## 🎯 What You Should See

### After Training

```
models/
├── cnn_model.h5              (~5-20 MB)
└── best_model.pkl            (~50-200 MB)
```

### Console Output

```
✓ Dataset loaded successfully
✓ Preprocessing pipeline complete
✓ Training complete

Model Performance:
  CNN: 99.2% accuracy
  SVM: 97.9% accuracy
  ...

✓ Models saved successfully
```

### Test Results

```
================================ test session starts ================================
platform win32 -- Python 3.11.0
collected 35 items

tests/test_prediction.py::test_grayscale_28x28_output_shape PASSED           [  2%]
tests/test_prediction.py::test_rgb_image_output_shape PASSED                 [  5%]
...
================================ 35 passed in 8.2s =================================
```

### API Response

```json
{
  "digit": 5,
  "confidence": 0.998712,
  "probabilities": {
    "0": 0.000012, "1": 0.000003, ..., "5": 0.998712, ...
  },
  "model_type": "CNN",
  "processing_time_ms": 4.2031
}
```

---

## 🔧 Troubleshooting

### Issue: "Python not found"
**Solution:** Install Python 3.11+ and add to PATH

### Issue: "ModuleNotFoundError: No module named 'src'"
**Solution:** Set PYTHONPATH
```batch
set PYTHONPATH=d:\hand_written\HandwrittenDigits
```

### Issue: "Model file not found"
**Solution:** Train models first by running the Jupyter notebook

### Issue: "Port 8000 already in use"
**Solution:** Use different port
```batch
uvicorn api.app:app --port 8080
```

### Issue: "TensorFlow not found" or "CUDA errors"
**Solution:** Install CPU-only TensorFlow (already in requirements.txt)

### Issue: Tests fail with "import error"
**Solution:** Activate virtual environment first
```batch
venv\Scripts\activate
pytest tests/ -v
```

---

## 📚 Learn More

| Resource | Description |
|----------|-------------|
| `README.md` | Complete project documentation |
| `PROJECT_SUMMARY.md` | Quick overview and checklist |
| `PROJECT_INDEX.md` | Complete file reference |
| `reports/EDA_Report.md` | Exploratory data analysis |
| `reports/Model_Comparison_Report.md` | Model performance analysis |
| `reports/Challenges_Report.md` | Technical challenges and solutions |
| http://localhost:8000/docs | Interactive API documentation |

---

## ⏱️ Time Estimates

| Task | Time | Difficulty |
|------|------|------------|
| Setup & Installation | 5 min | ⭐ Easy |
| Train Models | 30-60 min | ⭐⭐ Medium |
| Run Tests | 2 min | ⭐ Easy |
| Start API | 1 min | ⭐ Easy |
| Docker Build | 5 min | ⭐⭐ Medium |
| **Total** | **~45-75 min** | — |

---

## 🎓 Academic Submission

For academic requirements, submit:

1. **Jupyter Notebook:**
   - `notebooks/Handwritten_Digits_End_To_End.ipynb`
   - Executed version with all outputs

2. **Reports:**
   - `reports/EDA_Report.md`
   - `reports/Model_Comparison_Report.md`
   - `reports/Challenges_Report.md`

3. **Source Code:**
   - Entire `src/` directory
   - `api/app.py`
   - `tests/test_prediction.py`

4. **Configuration:**
   - `config.yaml`
   - `requirements.txt`
   - `Dockerfile`

5. **Documentation:**
   - `README.md`
   - `PROJECT_SUMMARY.md`

---

## ✅ Checklist

- [ ] Python 3.11+ installed
- [ ] Virtual environment created
- [ ] Dependencies installed
- [ ] Jupyter Notebook executed
- [ ] Models saved to `models/`
- [ ] Tests passing
- [ ] API running locally
- [ ] Docker image built (optional)
- [ ] Reviewed all reports

---

## 🎉 Success!

Once you complete these steps, you'll have:

✅ A trained 99.2% accuracy digit classifier  
✅ Production-ready REST API  
✅ Complete test suite  
✅ Professional documentation  
✅ Docker deployment  
✅ Academic-quality notebook  

**Need help?** Check the troubleshooting section or review the README.md.

---

*Getting Started Guide | Handwritten Digit Recognition System v1.0.0*
