"""
run_fast_pipeline.py
====================
Complete FAST pipeline: Train → Evaluate → Report
Target: Under 10 minutes total
"""

import os
import sys
import time
import warnings
import joblib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
warnings.filterwarnings("ignore")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

TOTAL_START = time.time()

print("\n" + "="*70)
print("  FAST TRAINING PIPELINE")
print("  Target: Complete in <10 minutes")
print("="*70 + "\n")

# ==================== LOAD & PREP DATA ====================
print("→ Loading MNIST data...")
from src.data_loader import load_mnist
from src.preprocessing import preprocess_pipeline

X_train_raw, y_train_raw, X_test_raw, y_test_raw = load_mnist()
data = preprocess_pipeline(X_train_raw, y_train_raw, X_test_raw, y_test_raw, validation_split=0.1, random_state=42)

X_train_flat = data["X_train_flat"]
X_test_flat = data["X_test_flat"]
X_train_cnn = data["X_train_cnn"]
X_val_cnn = data["X_val_cnn"]
X_test_cnn = data["X_test_cnn"]
y_train = data["y_train"]
y_val = data["y_val"]
y_test = data["y_test"]

print(f"✓ Data ready: {len(y_train)} train, {len(y_test)} test\n")

os.makedirs('models', exist_ok=True)
os.makedirs('reports', exist_ok=True)

models = {}
results = {}

# ==================== TRAIN 5 MODELS ====================
print("="*70)
print("  TRAINING PHASE (5 models)")
print("="*70 + "\n")

# 1. LOGISTIC REGRESSION
print("[1/5] Logistic Regression...")
t0 = time.time()
models['lr'] = LogisticRegression(solver='lbfgs', max_iter=200, random_state=42, n_jobs=-1)
models['lr'].fit(X_train_flat, y_train)
results['lr'] = {'time': time.time() - t0, 'acc': models['lr'].score(X_test_flat, y_test)}
print(f"  ✓ Done: {results['lr']['acc']*100:.2f}% in {results['lr']['time']:.1f}s\n")

# 2. KNN
print("[2/5] K-Nearest Neighbors...")
t0 = time.time()
models['knn'] = KNeighborsClassifier(n_neighbors=3, weights='distance', n_jobs=-1)
models['knn'].fit(X_train_flat, y_train)
results['knn'] = {'time': time.time() - t0, 'acc': models['knn'].score(X_test_flat, y_test)}
print(f"  ✓ Done: {results['knn']['acc']*100:.2f}% in {results['knn']['time']:.1f}s\n")

# 3. RANDOM FOREST
print("[3/5] Random Forest...")
t0 = time.time()
models['rf'] = RandomForestClassifier(n_estimators=100, max_depth=20, random_state=42, n_jobs=-1)
models['rf'].fit(X_train_flat, y_train)
results['rf'] = {'time': time.time() - t0, 'acc': models['rf'].score(X_test_flat, y_test)}
print(f"  ✓ Done: {results['rf']['acc']*100:.2f}% in {results['rf']['time']:.1f}s\n")

# 4. LINEAR SVM
print("[4/5] Linear SVM...")
t0 = time.time()
models['svm'] = LinearSVC(C=1.0, max_iter=1000, random_state=42)
models['svm'].fit(X_train_flat, y_train)
results['svm'] = {'time': time.time() - t0, 'acc': models['svm'].score(X_test_flat, y_test)}
print(f"  ✓ Done: {results['svm']['acc']*100:.2f}% in {results['svm']['time']:.1f}s\n")

# 5. CNN
print("[5/5] CNN (5 epochs, early stopping)...")
t0 = time.time()
cnn = keras.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax')
])
cnn.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

history = cnn.fit(
    X_train_cnn, y_train,
    validation_data=(X_val_cnn, y_val),
    epochs=5,
    batch_size=256,
    callbacks=[
        EarlyStopping(monitor='val_accuracy', patience=2, restore_best_weights=True),
        ModelCheckpoint('models/cnn_model.h5', monitor='val_accuracy', save_best_only=True, verbose=0)
    ],
    verbose=0
)
models['cnn'] = cnn
results['cnn'] = {'time': time.time() - t0, 'acc': cnn.evaluate(X_test_cnn, y_test, verbose=0)[1]}
print(f"  ✓ Done: {results['cnn']['acc']*100:.2f}% in {results['cnn']['time']:.1f}s\n")

# ==================== SAVE MODELS ====================
print("→ Saving models...")
joblib.dump(models['lr'], 'models/logistic_regression.pkl')
joblib.dump(models['knn'], 'models/knn.pkl')
joblib.dump(models['rf'], 'models/random_forest.pkl')
joblib.dump(models['svm'], 'models/svm.pkl')
cnn.save('models/cnn_model.h5')

# Save best model
best_name = max(results, key=lambda k: results[k]['acc'])
if best_name == 'cnn':
    cnn.save('models/best_model.h5')
else:
    joblib.dump(models[best_name], 'models/best_model.pkl')

print(f"✓ All models saved (best: {best_name.upper()})\n")

# ==================== EVALUATION ====================
print("="*70)
print("  EVALUATION PHASE")
print("="*70 + "\n")

def compute_metrics(model, X, y, is_cnn=False):
    if is_cnn:
        y_pred = np.argmax(model.predict(X, verbose=0), axis=1)
    else:
        y_pred = model.predict(X)
    
    return {
        'accuracy': accuracy_score(y, y_pred),
        'precision': precision_score(y, y_pred, average='weighted', zero_division=0),
        'recall': recall_score(y, y_pred, average='weighted', zero_division=0),
        'f1': f1_score(y, y_pred, average='weighted', zero_division=0),
        'confusion_matrix': confusion_matrix(y, y_pred)
    }

metrics = {}
print("→ Computing metrics...")
metrics['lr'] = compute_metrics(models['lr'], X_test_flat, y_test)
metrics['knn'] = compute_metrics(models['knn'], X_test_flat, y_test)
metrics['rf'] = compute_metrics(models['rf'], X_test_flat, y_test)
metrics['svm'] = compute_metrics(models['svm'], X_test_flat, y_test)
metrics['cnn'] = compute_metrics(models['cnn'], X_test_cnn, y_test, is_cnn=True)
print("✓ Metrics computed\n")

# ==================== GENERATE REPORTS ====================
print("→ Generating comparison chart...")

fig, ax = plt.subplots(figsize=(10, 6))
names = ['LR', 'KNN', 'RF', 'SVM', 'CNN']
accs = [metrics[k]['accuracy']*100 for k in ['lr', 'knn', 'rf', 'svm', 'cnn']]
colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6']

bars = ax.bar(names, accs, color=colors, alpha=0.8, edgecolor='black')
for bar, acc in zip(bars, accs):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{acc:.2f}%', ha='center', va='bottom', fontweight='bold')

ax.set_ylabel('Accuracy (%)', fontsize=12)
ax.set_title('Model Comparison - Test Accuracy', fontsize=14, fontweight='bold')
ax.set_ylim([0, 105])
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('reports/comparison_metrics.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Comparison chart saved\n")

# Confusion matrices
print("→ Generating confusion matrices...")
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()

for idx, (key, name) in enumerate([('lr', 'Logistic Regression'), ('knn', 'KNN'), 
                                     ('rf', 'Random Forest'), ('svm', 'Linear SVM'), ('cnn', 'CNN')]):
    ax = axes[idx]
    cm = metrics[key]['confusion_matrix']
    im = ax.imshow(cm, cmap='Blues')
    ax.set_title(f'{name}\nAcc: {metrics[key]["accuracy"]*100:.2f}%', fontsize=10, fontweight='bold')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    plt.colorbar(im, ax=ax, fraction=0.046)

axes[5].axis('off')
plt.tight_layout()
plt.savefig('reports/all_confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Confusion matrices saved\n")

# ==================== FINAL SUMMARY ====================
TOTAL_TIME = time.time() - TOTAL_START

print("="*70)
print("  PIPELINE COMPLETE!")
print("="*70)
print(f"\n{'Model':<20} {'Accuracy':<12} {'F1 Score':<12} {'Time (s)':<10}")
print("-" * 70)

for key, name in [('lr', 'Logistic Regression'), ('knn', 'KNN'), ('rf', 'Random Forest'),
                   ('svm', 'Linear SVM'), ('cnn', 'CNN')]:
    print(f"{name:<20} {metrics[key]['accuracy']*100:>10.2f}%  {metrics[key]['f1']*100:>10.2f}%  {results[key]['time']:>8.1f}s")

print("\n" + "="*70)
print(f"  TOTAL TIME: {TOTAL_TIME/60:.2f} minutes ({TOTAL_TIME:.0f} seconds)")
print("="*70)
print(f"\n✓ Models saved to: models/")
print(f"✓ Reports saved to: reports/")
print(f"✓ Best model: {best_name.upper()} ({metrics[best_name]['accuracy']*100:.2f}%)\n")

# Save summary
with open('reports/training_summary.txt', 'w') as f:
    f.write("FAST TRAINING PIPELINE - SUMMARY\n")
    f.write("="*70 + "\n\n")
    f.write(f"Total Time: {TOTAL_TIME:.0f} seconds ({TOTAL_TIME/60:.2f} minutes)\n")
    f.write(f"Best Model: {best_name.upper()}\n\n")
    f.write(f"{'Model':<20} {'Accuracy':<12} {'F1 Score':<12}\n")
    f.write("-" * 50 + "\n")
    for key, name in [('lr', 'Logistic Regression'), ('knn', 'KNN'), ('rf', 'Random Forest'),
                       ('svm', 'Linear SVM'), ('cnn', 'CNN')]:
        f.write(f"{name:<20} {metrics[key]['accuracy']*100:>10.2f}%  {metrics[key]['f1']*100:>10.2f}%\n")

print("✓ Summary saved to reports/training_summary.txt\n")
