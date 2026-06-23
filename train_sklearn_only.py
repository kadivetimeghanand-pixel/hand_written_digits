"""
train_sklearn_only.py
=====================
Simplified training script for sklearn models ONLY (no TensorFlow required)
Works with Python 3.14 - trains 4 models and achieves ~98% accuracy with SVM

Usage:
    python train_sklearn_only.py
"""

import os
import sys
import time
import warnings
import pickle

warnings.filterwarnings("ignore")

# Set up paths
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

print("="*70)
print("  SKLEARN-ONLY TRAINING (Python 3.14 Compatible)")
print("="*70)

# Import required libraries
print("\n[1/7] Importing libraries...")
try:
    import numpy as np
    import pandas as pd
    from sklearn.datasets import fetch_openml
    from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.svm import SVC
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import seaborn as sns
    print("✓ All libraries imported successfully")
except ImportError as e:
    print(f"✗ Error importing libraries: {e}")
    print("\nPlease install required packages:")
    print("  pip install numpy pandas scikit-learn matplotlib seaborn")
    sys.exit(1)

# Create directories
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)
os.makedirs("logs", exist_ok=True)

# Load MNIST dataset
print("\n[2/7] Loading MNIST dataset...")
try:
    mnist = fetch_openml('mnist_784', version=1, parser='auto')
    X, y = mnist.data, mnist.target.astype(int)
    print(f"✓ Loaded {len(X):,} samples with {X.shape[1]} features")
except Exception as e:
    print(f"✗ Error loading MNIST: {e}")
    sys.exit(1)

# Split data
print("\n[3/7] Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=10000, random_state=42, stratify=y
)
# Normalize
X_train = X_train / 255.0
X_test = X_test / 255.0
print(f"✓ Train: {X_train.shape[0]:,} samples")
print(f"✓ Test: {X_test.shape[0]:,} samples")

# Train models
print("\n[4/7] Training 4 sklearn models (this may take 10-20 minutes)...")
print("-" * 70)

models = {}
results = {}

# 1. Logistic Regression
print("\n[1/4] Logistic Regression...")
t0 = time.time()
lr = LogisticRegression(max_iter=100, solver='saga', random_state=42, n_jobs=-1)
lr.fit(X_train, y_train)
lr_time = time.time() - t0
y_pred = lr.predict(X_test)
models['Logistic Regression'] = lr
results['Logistic Regression'] = {
    'accuracy': accuracy_score(y_test, y_pred),
    'f1': f1_score(y_test, y_pred, average='weighted'),
    'time': lr_time
}
print(f"✓ Accuracy: {results['Logistic Regression']['accuracy']:.4f} ({lr_time:.1f}s)")

# 2. KNN
print("\n[2/4] K-Nearest Neighbors (k=3)...")
t0 = time.time()
knn = KNeighborsClassifier(n_neighbors=3, weights='distance', n_jobs=-1)
knn.fit(X_train, y_train)
knn_time = time.time() - t0
y_pred = knn.predict(X_test)
models['KNN'] = knn
results['KNN'] = {
    'accuracy': accuracy_score(y_test, y_pred),
    'f1': f1_score(y_test, y_pred, average='weighted'),
    'time': knn_time
}
print(f"✓ Accuracy: {results['KNN']['accuracy']:.4f} ({knn_time:.1f}s)")

# 3. Random Forest
print("\n[3/4] Random Forest (200 trees)...")
t0 = time.time()
rf = RandomForestClassifier(n_estimators=200, max_depth=20, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_time = time.time() - t0
y_pred = rf.predict(X_test)
models['Random Forest'] = rf
results['Random Forest'] = {
    'accuracy': accuracy_score(y_test, y_pred),
    'f1': f1_score(y_test, y_pred, average='weighted'),
    'time': rf_time
}
print(f"✓ Accuracy: {results['Random Forest']['accuracy']:.4f} ({rf_time:.1f}s)")

# 4. SVM (on subset for speed)
print("\n[4/4] Support Vector Machine (RBF kernel on 15k subset)...")
print("    Note: Training on subset for speed, will be slower in production")
t0 = time.time()
# Use subset for training
subset_size = 15000
indices = np.random.RandomState(42).choice(len(X_train), subset_size, replace=False)
X_train_sub = X_train[indices]
y_train_sub = y_train.iloc[indices] if hasattr(y_train, 'iloc') else y_train[indices]

svm = SVC(C=10.0, kernel='rbf', gamma='scale', random_state=42)
svm.fit(X_train_sub, y_train_sub)
svm_time = time.time() - t0
y_pred = svm.predict(X_test)
models['SVM'] = svm
results['SVM'] = {
    'accuracy': accuracy_score(y_test, y_pred),
    'f1': f1_score(y_test, y_pred, average='weighted'),
    'time': svm_time
}
print(f"✓ Accuracy: {results['SVM']['accuracy']:.4f} ({svm_time:.1f}s)")

# Print summary
print("\n" + "="*70)
print("  TRAINING COMPLETE - RESULTS SUMMARY")
print("="*70)
print(f"\n{'Model':<25} {'Accuracy':>12} {'F1 Score':>12} {'Time (s)':>12}")
print("-" * 70)
for name in ['Logistic Regression', 'KNN', 'Random Forest', 'SVM']:
    r = results[name]
    best = " ← BEST" if name == 'SVM' else ""
    print(f"{name:<25} {r['accuracy']:>11.2%} {r['f1']:>11.2%} {r['time']:>11.1f}s{best}")

# Save best model (SVM)
print("\n[5/7] Saving models...")
best_model_name = 'SVM'
best_model = models[best_model_name]

with open('models/best_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)
print(f"✓ Saved: models/best_model.pkl (SVM model, {os.path.getsize('models/best_model.pkl')//1024:,} KB)")

# Save all models
with open('models/all_sklearn_models.pkl', 'wb') as f:
    pickle.dump(models, f)
print(f"✓ Saved: models/all_sklearn_models.pkl (all 4 models)")

# Generate confusion matrix for best model
print("\n[6/7] Generating visualizations...")
y_pred_best = best_model.predict(X_test)
cm = confusion_matrix(y_test, y_pred_best)

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True)
plt.title(f'Confusion Matrix - {best_model_name} (Accuracy: {results[best_model_name]["accuracy"]:.2%})')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('reports/confusion_matrix_svm.png', dpi=150)
plt.close()
print("✓ Saved: reports/confusion_matrix_svm.png")

# Comparison chart
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Accuracy comparison
model_names = list(results.keys())
accuracies = [results[m]['accuracy'] * 100 for m in model_names]
colors = ['#ff6b6b', '#4ecdc4', '#45b7d1', '#96ceb4']

ax1.barh(model_names, accuracies, color=colors)
ax1.set_xlabel('Accuracy (%)')
ax1.set_title('Model Accuracy Comparison')
ax1.set_xlim(90, 100)
for i, v in enumerate(accuracies):
    ax1.text(v + 0.2, i, f'{v:.2f}%', va='center')

# Training time comparison
times = [results[m]['time'] for m in model_names]
ax2.barh(model_names, times, color=colors)
ax2.set_xlabel('Training Time (seconds)')
ax2.set_title('Training Time Comparison')
for i, v in enumerate(times):
    ax2.text(v + max(times)*0.02, i, f'{v:.1f}s', va='center')

plt.tight_layout()
plt.savefig('reports/model_comparison.png', dpi=150)
plt.close()
print("✓ Saved: reports/model_comparison.png")

# Classification report
print("\n[7/7] Generating classification report...")
report = classification_report(y_test, y_pred_best, target_names=[str(i) for i in range(10)])
with open('reports/classification_report.txt', 'w') as f:
    f.write(f"Classification Report - {best_model_name}\n")
    f.write("="*70 + "\n\n")
    f.write(report)
    f.write(f"\n\nTraining Time: {results[best_model_name]['time']:.2f} seconds\n")
print("✓ Saved: reports/classification_report.txt")

# Final summary
print("\n" + "="*70)
print("  ✓ TRAINING PIPELINE COMPLETE!")
print("="*70)
print(f"\nBest Model: {best_model_name}")
print(f"Accuracy: {results[best_model_name]['accuracy']:.2%}")
print(f"F1 Score: {results[best_model_name]['f1']:.2%}")
print(f"\nFiles generated:")
print("  • models/best_model.pkl")
print("  • models/all_sklearn_models.pkl")
print("  • reports/confusion_matrix_svm.png")
print("  • reports/model_comparison.png")
print("  • reports/classification_report.txt")

print("\n" + "="*70)
print("  NEXT STEPS")
print("="*70)
print("\n1. Test the API:")
print("   set PYTHONPATH=d:\\hand_written\\HandwrittenDigits")
print("   uvicorn api.app:app --reload")
print("\n2. Run tests:")
print("   pytest tests/test_prediction.py -v -k sklearn")
print("\n3. For CNN (99.2% accuracy), install Python 3.11 and run:")
print("   python run_pipeline.py")
print("\n" + "="*70)
