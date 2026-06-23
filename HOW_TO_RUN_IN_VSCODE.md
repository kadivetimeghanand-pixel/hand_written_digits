# How to Run This Project in VS Code

**Quick Start Guide** - Last Updated: June 23, 2026

---

## ✅ Your Project is Ready!

Everything is **already trained and working**. You just need to start the server.

---

## 🚀 Option 1: Run API Server in VS Code (Recommended)

### Step 1: Open Project in VS Code

```bash
# Open VS Code in this directory
cd D:\hand_written\HandwrittenDigits
code .
```

### Step 2: Open Terminal in VS Code

- Press `` Ctrl + ` `` (backtick) to open integrated terminal
- Or: Menu → Terminal → New Terminal

### Step 3: Start the API Server

```bash
# In VS Code terminal, run:
.\venv310\Scripts\python.exe -m uvicorn api.app:app --host 127.0.0.1 --port 8000 --reload
```

**You should see:**
```
INFO: Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
INFO: Started reloader process
INFO: Started server process
INFO: Waiting for application startup.
INFO: Application startup complete.
```

### Step 4: Test in Browser

Open your browser and go to:

- **Interactive API Docs:** http://127.0.0.1:8000/docs
- **API Health:** http://127.0.0.1:8000/health
- **Model Info:** http://127.0.0.1:8000/model/info

---

## 🎯 Option 2: Run Training Pipeline (If You Want to Retrain)

**Note:** Models are already trained. Only run this if you want fresh models.

```bash
# In VS Code terminal:
.\venv310\Scripts\python.exe run_fast_pipeline.py
```

**Time:** ~4-5 minutes  
**Output:** All 5 models trained + reports generated

---

## 🧪 Option 3: Run Tests

```bash
# In VS Code terminal:
.\venv310\Scripts\python.exe -m pytest tests/test_prediction.py -v
```

**Expected:** 55 tests pass ✅

---

## 📸 Option 4: Test Prediction with an Image

### Method 1: Using curl (in terminal)

```bash
# Test with your test image
curl -X POST "http://127.0.0.1:8000/predict" -F "file=@test_digit.png"
```

### Method 2: Using Swagger UI (in browser)

1. Go to http://127.0.0.1:8000/docs
2. Click on `/predict` endpoint
3. Click "Try it out"
4. Click "Choose File" and select an image
5. Click "Execute"
6. See the prediction result!

---

## 🐍 Option 5: Run Python Code Directly

Create a new file `test_api.py` in VS Code:

```python
import requests

# Test health endpoint
response = requests.get("http://127.0.0.1:8000/health")
print("Health:", response.json())

# Test prediction
with open("test_digit.png", "rb") as f:
    files = {"file": f}
    response = requests.post("http://127.0.0.1:8000/predict", files=files)
    print("Prediction:", response.json())
```

Run it:
```bash
.\venv310\Scripts\python.exe test_api.py
```

---

## 🔧 VS Code Configuration (Optional)

### Set Python Interpreter

1. Press `Ctrl + Shift + P`
2. Type "Python: Select Interpreter"
3. Choose `.\venv310\Scripts\python.exe`

### Create launch.json for Debugging

Create `.vscode/launch.json`:

```json
{
    "version": "0.2.0",
    "configurations": [
        {
            "name": "FastAPI Server",
            "type": "python",
            "request": "launch",
            "module": "uvicorn",
            "args": [
                "api.app:app",
                "--reload",
                "--host",
                "127.0.0.1",
                "--port",
                "8000"
            ],
            "jinja": true,
            "justMyCode": false,
            "console": "integratedTerminal"
        },
        {
            "name": "Run Tests",
            "type": "python",
            "request": "launch",
            "module": "pytest",
            "args": [
                "tests/test_prediction.py",
                "-v"
            ],
            "console": "integratedTerminal"
        }
    ]
}
```

Now you can:
- Press `F5` to start debugging the API
- Select "Run Tests" to debug tests

---

## 📁 Project Structure (What You See in VS Code)

```
HandwrittenDigits/
├── api/
│   └── app.py              ← FastAPI application
├── src/
│   ├── train.py            ← Model training
│   ├── predict.py          ← Prediction logic
│   ├── data_loader.py      ← Data loading
│   ├── evaluate.py         ← Model evaluation
│   └── preprocessing.py    ← Data preprocessing
├── tests/
│   └── test_prediction.py  ← All tests
├── models/                 ← Trained models (6 files)
├── reports/                ← Charts and reports
├── requirements.txt        ← Dependencies
├── config.yaml             ← Configuration
└── README.md               ← Documentation
```

---

## 🛠️ Common Commands Reference

| Task | Command |
|------|---------|
| **Start API Server** | `.\venv310\Scripts\python.exe -m uvicorn api.app:app --reload` |
| **Run Tests** | `.\venv310\Scripts\python.exe -m pytest tests/test_prediction.py -v` |
| **Train Models** | `.\venv310\Scripts\python.exe run_fast_pipeline.py` |
| **Check Python Version** | `.\venv310\Scripts\python.exe --version` |
| **Install Dependencies** | `.\venv310\Scripts\pip install -r requirements.txt` |

---

## 🎯 Quick Test Checklist

Once server is running, test these URLs in your browser:

- [ ] http://127.0.0.1:8000/ - Should show API info
- [ ] http://127.0.0.1:8000/health - Should show "healthy"
- [ ] http://127.0.0.1:8000/docs - Should show Swagger UI
- [ ] http://127.0.0.1:8000/model/info - Should show CNN model info

---

## ❌ Troubleshooting

### Port Already in Use

```bash
# Kill existing process on port 8000
netstat -ano | findstr :8000
taskkill /PID <process_id> /F

# Or use a different port
.\venv310\Scripts\python.exe -m uvicorn api.app:app --port 8001
```

### Module Not Found Error

```bash
# Make sure you're in the right directory
cd D:\hand_written\HandwrittenDigits

# Reinstall dependencies
.\venv310\Scripts\pip install -r requirements.txt
```

### Models Not Found

```bash
# Retrain models
.\venv310\Scripts\python.exe run_fast_pipeline.py
```

---

## 🎉 Success Indicators

You know everything is working when:

✅ Terminal shows: `INFO: Uvicorn running on http://127.0.0.1:8000`  
✅ Browser at http://127.0.0.1:8000/docs shows Swagger UI  
✅ http://127.0.0.1:8000/health shows `"status": "healthy"`  
✅ All tests pass: `55 passed in X seconds`

---

## 📞 Quick Help

**Server not starting?**
- Check if port 8000 is free
- Make sure you're in the project directory
- Verify virtual environment is activated

**Tests failing?**
- Models might be missing - run `run_fast_pipeline.py`
- Check Python version: Should be 3.10.x

**Can't access API?**
- Server must be running first
- Use http://127.0.0.1:8000 (not localhost sometimes has issues)
- Check Windows Firewall if needed

---

## 🚀 Ready to Code!

Your development environment is **100% ready**. Just start the server and begin testing!

```bash
# Start coding!
code .
```

**Pro tip:** Keep the terminal open with the server running, and open another terminal for running tests or other commands.

---

**Last Updated:** June 23, 2026  
**Status:** ✅ Everything Working  
**Happy Coding!** 🎉
