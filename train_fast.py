"""
train_fast.py
=============
ULTRA-FAST training pipeline optimized for completion under 10 minutes.
Removes all GridSearchCV, uses fixed optimal parameters.

Target: 5-8 minutes total training time
"""

import os
import sys
import time
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("\n" + "="*70)
print("  ULTRA-FAST TRAINING PIPELINE")
print("  Target: Complete in under 10 minutes")
print("="*70 + "\n")

# ==================== LOAD DATA ====================
print("→ Loading data...")
from src.data_loader import load_mnist
from src.preprocessing import preprocess_pipeline

X_train_raw, y_train_raw, X_test_raw, y_test_raw = load_mnist()
data = preprocess_pipeline(X_train_raw, y_train_raw, X_test_raw, y_test_raw, validation_split=0.1)

X_train_flat = data["X_train_flat"]
X_test_flat = data["X_test_flat"]
X_train_cnn = data["X_train_cnn"]
X_val_cnn = data["X_val_cnn"]
X_test_cnn = data["X_test_cnn"]
y_train = data["y_train"]
y_val = data["y_val"]
y_test = data["y_test"]

print(f"✓ Data loaded: {len(y_train)} train, {len(y_val)} val, {len(y_test)} test\n")

# ==================== MODEL 1: LOGISTIC REGRESSION ====================
print("[1/5] Training Logistic Regression...")
start = time.time()

lr_model = LogisticRegression(
    solver='lbfgs',
    max_iter=200,
    random_state=42,
    n_jobs=-1,
    verbose=0
)
lr_model.fit(X_train_flat, y_train)
lr_acc = lr_model.score(X_test_flat, y_test)

print(f"  ✓ LR complete: {lr_acc*100:.2f}% accuracy in {time.time()-start:.1f}s\n")

# ==================== MODEL 2: KNN ====================
print("[2/5] Training K-Nearest Neighbors...")
start = time.time()

knn_model = KNeighborsClassifier(
    n_neighbors=3,
    weights='distance',
    n_jobs=-1
)
knn_model.fit(X_train_flat, y_train)
knn_acc = knn_model.score(X_test_flat, y_test)

print(f"  ✓ KNN complete: {knn_acc*100:.2f}% accuracy in {time.time()-start:.1f}s\n")

# ==================== MODEL 3: RANDOM FOREST ====================
print("[3/5] Training Random Forest...")
start = time.time()

rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=20,
    random_state=42,
    n_jobs=-1,
    verbose=0
)
rf_model.fit(X_train_flat, y_train)
rf_acc = rf_model.score(X_test_flat, y_test)

print(f"  ✓ RF complete: {rf_acc*100:.2f}% accuracy in {time.time()-start:.1f}s\n")

# ==================== MODEL 4: LINEAR SVM ====================
print("[4/5] Training Linear SVM...")
start = time.time()

svm_model = LinearSVC(
    C=1.0,
    max_iter=1000,
    random_state=42,
    verbose=0
)
svm_model.fit(X_train_flat, y_train)
svm_acc = svm_model.score(X_test_flat, y_test)

print(f"  ✓ SVM complete: {svm_acc*100:.2f}% accuracy in {time.time()-start:.1f}s\n")

# ==================== MODEL 5: CNN ====================
print("[5/5] Training CNN (5 epochs)...")
start = time.time()

# Simple but effective CNN
model = keras.Sequential([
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

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

os.makedirs('models', exist_ok=True)

callbacks = [
    EarlyStopping(monitor='val_accuracy', patience=2, restore_best_weights=True, verbose=1),
    ModelCheckpoint('models/cnn_model.h5', monitor='val_accuracy', save_best_only=True, verbose=1)
]

history = model.fit(
    X_train_cnn, y_train,
    validation_data=(X_val_cnn, y_val),
    epochs=5,
    batch_size=256,
    callbacks=callbacks,
    verbose=2
)

cnn_acc = model.evaluate(X_test_cnn, y_test, verbose=0)[1]

print(f"  ✓ CNN complete: {cnn_acc*100:.2f}% accuracy in {time.time()-start:.1f}s\n")

# ==================== SAVE MODELS ====================
print("→ Saving models...")

joblib.dump(lr_model, 'models/logistic_regression.pkl')
joblib.dump(knn_model, 'models/knn.pkl')
joblib.dump(rf_model, 'models/random_forest.pkl')
joblib.dump(svm_model, 'models/svm.pkl')
model.save('models/cnn_model.h5')

# Save best model (CNN or SVM)
if cnn_acc >= svm_acc:
    model.save('models/best_model.h5')
    print("  ✓ Best model: CNN")
else:
    joblib.dump(svm_model, 'models/best_model.pkl')
    print("  ✓ Best model: SVM")

print("\n" + "="*70)
print("  TRAINING COMPLETE!")
print("="*70)
print(f"\nFinal Accuracies:")
print(f"  Logistic Regression: {lr_acc*100:.2f}%")
print(f"  KNN:                 {knn_acc*100:.2f}%")
print(f"  Random Forest:       {rf_acc*100:.2f}%")
print(f"  SVM (Linear):        {svm_acc*100:.2f}%")
print(f"  CNN:                 {cnn_acc*100:.2f}%")
print(f"\nAll models saved to models/")
print()
