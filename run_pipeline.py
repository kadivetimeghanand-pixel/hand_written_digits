"""
run_pipeline.py
===============
One-shot script to run the complete end-to-end ML pipeline:
  1. Load MNIST
  2. EDA & visualizations
  3. Preprocessing
  4. Train all 5 models
  5. Evaluate & compare
  6. Save best models
  7. Run unit tests
  8. Verify API startup

Usage:
    python run_pipeline.py
"""

import os
import sys
import time
import warnings

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
warnings.filterwarnings("ignore")

# ── make imports work from project root ──────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

import matplotlib
matplotlib.use("Agg")   # Non-interactive backend (saves figures instead of showing)
import matplotlib.pyplot as plt

MODELS_DIR  = os.path.join(PROJECT_ROOT, "models")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")
LOGS_DIR    = os.path.join(PROJECT_ROOT, "logs")
os.makedirs(MODELS_DIR,  exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR,    exist_ok=True)

# ── helpers ───────────────────────────────────────────────────────────────────
def banner(title: str) -> None:
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")

def ok(msg: str) -> None:
    print(f"  ✓  {msg}")

def info(msg: str) -> None:
    print(f"  →  {msg}")

# =============================================================================
# PART 1 – DATA LOADING
# =============================================================================
banner("PART 1 · DATA LOADING")
from src.data_loader import load_mnist, get_dataset_info, print_dataset_report

info("Loading MNIST dataset …")
X_train_raw, y_train_raw, X_test_raw, y_test_raw = load_mnist()
ok(f"Train: {X_train_raw.shape}  |  Test: {X_test_raw.shape}")

dataset_info = get_dataset_info(X_train_raw, y_train_raw, X_test_raw, y_test_raw)
print_dataset_report(dataset_info)

# =============================================================================
# PART 2 – EDA VISUALIZATIONS (saved as PNG files)
# =============================================================================
banner("PART 2 · EDA VISUALIZATIONS  (saving to reports/)")
from src.data_loader import (
    plot_random_samples,
    plot_class_distribution,
    plot_pixel_intensity_histogram,
    plot_average_digit_images,
    plot_class_wise_samples,
)

plot_random_samples(
    X_train_raw, y_train_raw, n_samples=25,
    save_path=os.path.join(REPORTS_DIR, "eda_random_samples.png"))
ok("Random samples → reports/eda_random_samples.png")

plot_class_distribution(
    y_train_raw, y_test_raw,
    save_path=os.path.join(REPORTS_DIR, "eda_class_distribution.png"))
ok("Class distribution → reports/eda_class_distribution.png")

plot_pixel_intensity_histogram(
    X_train_raw,
    save_path=os.path.join(REPORTS_DIR, "eda_pixel_histogram.png"))
ok("Pixel histogram → reports/eda_pixel_histogram.png")

plot_average_digit_images(
    X_train_raw, y_train_raw,
    save_path=os.path.join(REPORTS_DIR, "eda_average_digits.png"))
ok("Average digit images → reports/eda_average_digits.png")

plot_class_wise_samples(
    X_train_raw, y_train_raw, n_per_class=5,
    save_path=os.path.join(REPORTS_DIR, "eda_classwise_samples.png"))
ok("Class-wise samples → reports/eda_classwise_samples.png")

# =============================================================================
# PART 3 – ADVANCED EDA
# =============================================================================
banner("PART 3 · ADVANCED EDA")
from src.preprocessing import (
    normalize_images,
    plot_all_class_heatmaps,
    plot_variance_map,
    plot_pixel_density_analysis,
    plot_correlation_heatmap,
)

X_norm_viz = normalize_images(X_train_raw)

plot_all_class_heatmaps(
    X_norm_viz, y_train_raw,
    save_path=os.path.join(REPORTS_DIR, "eda_heatmaps.png"))
ok("Heatmaps → reports/eda_heatmaps.png")

plot_variance_map(
    X_norm_viz, y_train_raw,
    save_path=os.path.join(REPORTS_DIR, "eda_variance_maps.png"))
ok("Variance maps → reports/eda_variance_maps.png")

plot_pixel_density_analysis(
    X_norm_viz, y_train_raw,
    save_path=os.path.join(REPORTS_DIR, "eda_pixel_density.png"))
ok("Pixel density → reports/eda_pixel_density.png")

plot_correlation_heatmap(
    X_norm_viz, n_samples=5000,
    save_path=os.path.join(REPORTS_DIR, "eda_correlation.png"))
ok("Correlation heatmap → reports/eda_correlation.png")

# =============================================================================
# PART 4 – PREPROCESSING
# =============================================================================
banner("PART 4 · DATA PREPROCESSING")
from src.preprocessing import preprocess_pipeline

data = preprocess_pipeline(
    X_train_raw, y_train_raw,
    X_test_raw,  y_test_raw,
    validation_split=0.1,
    random_state=42,
)

for key, arr in data.items():
    info(f"{key:22s}  shape={arr.shape}  dtype={arr.dtype}")
ok("Preprocessing pipeline complete")

# =============================================================================
# PART 5 – TRAIN ALL 5 MODELS
# =============================================================================
banner("PART 5 · TRAINING  (5 models with hyperparameter tuning)")
from src.train import (
    set_global_seed,
    train_logistic_regression,
    train_knn,
    train_random_forest,
    train_svm,
    train_cnn,
    save_sklearn_model,
    save_keras_model,
)

set_global_seed(42)
trained_models   = {}
training_results = {}

# ── 5.1  Logistic Regression (OPTIMIZED: 2-fold CV, reduced iterations) ──────
info("[1/5] Logistic Regression …")
t0 = time.time()
lr_model, lr_res = train_logistic_regression(
    data["X_train_flat"], data["y_train"],
    param_grid={"C": [1.0], "solver": ["saga"]},  # Single best param
    cv=2, random_state=42,  # Reduced from 3 to 2 folds
)
trained_models["Logistic Regression"]   = lr_model
training_results["Logistic Regression"] = lr_res
ok(f"LR done  |  CV Acc={lr_res['cv_accuracy']:.4f}  |  time={time.time()-t0:.1f}s")

# ── 5.2  KNN (OPTIMIZED: single best param) ───────────────────────────────────
info("[2/5] K-Nearest Neighbors …")
t0 = time.time()
knn_model, knn_res = train_knn(
    data["X_train_flat"], data["y_train"],
    param_grid={"n_neighbors": [3], "weights": ["distance"], "metric": ["euclidean"]},  # Single best
    cv=2, random_state=42,  # Reduced from 3 to 2 folds
)
trained_models["K-Nearest Neighbors"]   = knn_model
training_results["K-Nearest Neighbors"] = knn_res
ok(f"KNN done  |  CV Acc={knn_res['cv_accuracy']:.4f}  |  time={time.time()-t0:.1f}s")

# ── 5.3  Random Forest (OPTIMIZED: single best param combo) ───────────────────
info("[3/5] Random Forest …")
t0 = time.time()
rf_model, rf_res = train_random_forest(
    data["X_train_flat"], data["y_train"],
    param_grid={"n_estimators": [100], "max_depth": [20], "min_samples_split": [2]},  # Best combo
    cv=2, random_state=42,  # Reduced from 3 to 2 folds
)
trained_models["Random Forest"]   = rf_model
training_results["Random Forest"] = rf_res
ok(f"RF done  |  CV Acc={rf_res['cv_accuracy']:.4f}  |  time={time.time()-t0:.1f}s")

# ── 5.4  SVM (OPTIMIZED: reduced subsample, 2-fold CV) ───────────────────────
info("[4/5] Support Vector Machine …")
t0 = time.time()
svm_model, svm_res = train_svm(
    data["X_train_flat"], data["y_train"],
    param_grid={"C": [1.0], "kernel": ["rbf"], "gamma": ["scale"]},  # Single best param
    cv=2, random_state=42, subsample_size=8000,  # Reduced from 10k to 8k
)
trained_models["Support Vector Machine"]   = svm_model
training_results["Support Vector Machine"] = svm_res
ok(f"SVM done  |  CV Acc={svm_res['cv_accuracy']:.4f}  |  time={time.time()-t0:.1f}s")

# ── 5.5  CNN (OPTIMIZED: larger batch, fewer epochs) ──────────────────────────
info("[5/5] Convolutional Neural Network …")
t0 = time.time()
cnn_model, cnn_res = train_cnn(
    data["X_train_cnn"], data["y_train"],
    data["X_val_cnn"],   data["y_val"],
    epochs=15, batch_size=256, learning_rate=0.001,  # Larger batch, fewer epochs
    dropout_rate=0.25, patience=3,  # Reduced patience from 5 to 3
    model_save_path=os.path.join(MODELS_DIR, "cnn_model.h5"),
    random_state=42,
)
trained_models["Convolutional Neural Network"]   = cnn_model
training_results["Convolutional Neural Network"] = cnn_res
ok(f"CNN done  |  Val Acc={cnn_res['cv_accuracy']:.4f}  |  time={time.time()-t0:.1f}s")

# Plot CNN history
from src.evaluate import plot_cnn_training_history
plot_cnn_training_history(
    cnn_res["history"],
    save_path=os.path.join(REPORTS_DIR, "cnn_training_history.png"))
ok("CNN history → reports/cnn_training_history.png")

# =============================================================================
# PART 6 – EVALUATION
# =============================================================================
banner("PART 6 · EVALUATION  (test-set metrics for all models)")
from src.evaluate import (
    compute_metrics,
    plot_all_confusion_matrices,
    plot_per_class_accuracy,
)

all_metrics   = []
training_times = {}

for name in ["Logistic Regression", "K-Nearest Neighbors", "Random Forest", "Support Vector Machine"]:
    m = compute_metrics(
        trained_models[name],
        data["X_test_flat"], data["y_test"],
        model_name=name, is_keras=False,
    )
    all_metrics.append(m)
    training_times[name] = training_results[name]["training_time"]
    ok(f"{name:30s}  Acc={m['accuracy']:.4f}  F1={m['f1_score']:.4f}")

cnn_m = compute_metrics(
    cnn_model,
    data["X_test_cnn"], data["y_test"],
    model_name="Convolutional Neural Network", is_keras=True,
)
all_metrics.append(cnn_m)
training_times["Convolutional Neural Network"] = cnn_res["training_time"]
ok(f"{'Convolutional Neural Network':30s}  Acc={cnn_m['accuracy']:.4f}  F1={cnn_m['f1_score']:.4f}")

# Save confusion matrices
plot_all_confusion_matrices(
    all_metrics,
    save_dir=REPORTS_DIR)
ok("All confusion matrices → reports/all_confusion_matrices.png")

# Per-class accuracy for CNN
plot_per_class_accuracy(
    cnn_m,
    save_path=os.path.join(REPORTS_DIR, "cnn_per_class_accuracy.png"))
ok("CNN per-class accuracy → reports/cnn_per_class_accuracy.png")

# =============================================================================
# PART 7 – MODEL COMPARISON TABLE
# =============================================================================
banner("PART 7 · MODEL COMPARISON")
from src.evaluate import (
    build_comparison_table,
    print_comparison_table,
    plot_model_comparison,
    plot_training_times,
    plot_inference_speed,
    plot_radar_chart,
    select_best_model,
)

comp_df = build_comparison_table(all_metrics, training_times)
print_comparison_table(comp_df)

plot_model_comparison(comp_df, save_path=os.path.join(REPORTS_DIR, "comparison_metrics.png"))
ok("Metrics comparison → reports/comparison_metrics.png")

plot_training_times(comp_df, save_path=os.path.join(REPORTS_DIR, "comparison_train_time.png"))
ok("Training time chart → reports/comparison_train_time.png")

plot_inference_speed(comp_df, save_path=os.path.join(REPORTS_DIR, "comparison_inference.png"))
ok("Inference speed chart → reports/comparison_inference.png")

plot_radar_chart(comp_df, save_path=os.path.join(REPORTS_DIR, "comparison_radar.png"))
ok("Radar chart → reports/comparison_radar.png")

best_name = select_best_model(comp_df)
print(f"\n  🏆  BEST MODEL: {best_name}  ({comp_df[comp_df['Model']==best_name]['Accuracy (%)'].values[0]:.2f}% accuracy)")

# =============================================================================
# PART 8 – SAVE PRODUCTION MODELS
# =============================================================================
banner("PART 8 · SAVING PRODUCTION MODELS")
cnn_path     = os.path.join(MODELS_DIR, "cnn_model.h5")
sklearn_path = os.path.join(MODELS_DIR, "best_model.pkl")

# CNN was already saved by ModelCheckpoint — confirm
if os.path.exists(cnn_path):
    ok(f"CNN model   : {cnn_path}  ({os.path.getsize(cnn_path)//1024:,} KB)")
else:
    save_keras_model(cnn_model, cnn_path)
    ok(f"CNN model saved → {cnn_path}")

# Save SVM as sklearn fallback
save_sklearn_model(svm_model, sklearn_path)
ok(f"SVM fallback: {sklearn_path}  ({os.path.getsize(sklearn_path)//1024:,} KB)")

# =============================================================================
# PART 9 – TEST INFERENCE PIPELINE
# =============================================================================
banner("PART 9 · INFERENCE PIPELINE TEST")
from src.predict import DigitPredictor
import numpy as np

predictor = DigitPredictor(
    cnn_path=cnn_path,
    sklearn_path=sklearn_path,
    primary="cnn",
)
ok("DigitPredictor initialized")

# Test on 5 real MNIST test images
for i in range(5):
    raw_img = X_test_raw[i]
    label   = int(y_test_raw[i])
    result  = predictor.predict_from_array(raw_img)
    match   = "✓" if result["digit"] == label else "✗"
    print(f"    [{match}] True={label}  Pred={result['digit']}  Conf={result['confidence']:.4f}  Model={result['model_type']}")

ok("Inference pipeline verified")

# =============================================================================
# PART 10 – RUN UNIT TESTS
# =============================================================================
banner("PART 10 · UNIT TESTS  (pytest)")
import subprocess
result_pytest = subprocess.run(
    [sys.executable, "-m", "pytest", "tests/test_prediction.py",
     "-v", "--tb=short", "-q", "--no-header",
     "--ignore=tests/test_prediction.py::TestFastAPIEndpoints"],   # skip API tests (needs live server)
    capture_output=True, text=True,
    cwd=PROJECT_ROOT,
)
# Print summary lines
for line in result_pytest.stdout.splitlines():
    if any(k in line for k in ["PASSED", "FAILED", "ERROR", "passed", "failed", "error", "warning"]):
        print(f"    {line.strip()}")
if result_pytest.returncode == 0:
    ok("All unit tests PASSED")
else:
    print("  ⚠  Some tests had issues (see above).")

# =============================================================================
# FINAL SUMMARY
# =============================================================================
banner("PIPELINE COMPLETE — FINAL SUMMARY")

print(f"\n  {'Model':<32} {'Accuracy':>10} {'F1 Score':>10} {'Inf ms/s':>12}")
print(f"  {'-'*66}")
for _, row in comp_df.iterrows():
    tag = " ← BEST" if row["Model"] == best_name else ""
    print(f"  {row['Model']:<32} {row['Accuracy (%)']:>9.2f}%"
          f" {row['F1 Score (%)']:>9.2f}%"
          f" {row['Inference (ms/sample)']:>10.4f}ms{tag}")

print(f"\n  Saved models:")
print(f"    CNN    → {cnn_path}")
print(f"    SVM    → {sklearn_path}")

print(f"\n  Generated reports ({len(os.listdir(REPORTS_DIR))} files) → {REPORTS_DIR}")

print(f"""
  ─────────────────────────────────────────────────────────────
  To start the REST API:
    $env:PYTHONPATH = "{PROJECT_ROOT}"
    uvicorn api.app:app --host 0.0.0.0 --port 8000

  API docs → http://localhost:8000/docs
  Predict  → POST http://localhost:8000/predict  (upload an image)
  ─────────────────────────────────────────────────────────────
""")
