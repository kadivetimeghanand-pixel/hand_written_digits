# Exploratory Data Analysis Report
## Handwritten Digit Recognition System — MNIST Dataset

**Project:** Handwritten Digit Recognition using Machine Learning & Deep Learning  
**Dataset:** MNIST (Modified National Institute of Standards and Technology)  
**Author:** ML Engineering Team  
**Version:** 1.0.0  

---

## Table of Contents

1. [Dataset Overview](#1-dataset-overview)
2. [Data Structure & Types](#2-data-structure--types)
3. [Class Distribution Analysis](#3-class-distribution-analysis)
4. [Missing Value & Duplicate Analysis](#4-missing-value--duplicate-analysis)
5. [Memory Usage](#5-memory-usage)
6. [Pixel Intensity Analysis](#6-pixel-intensity-analysis)
7. [Average Digit Images](#7-average-digit-images)
8. [Pixel Variance Analysis](#8-pixel-variance-analysis)
9. [Pixel Density Analysis](#9-pixel-density-analysis)
10. [Correlation Analysis](#10-correlation-analysis)
11. [Key EDA Observations](#11-key-eda-observations)
12. [Implications for Modeling](#12-implications-for-modeling)

---

## 1. Dataset Overview

The MNIST dataset is the canonical benchmark for handwritten digit recognition. It was collected by combining two databases from NIST: special database 1 (SD-1) and special database 3 (SD-3).

| Property | Value |
|---|---|
| Dataset Name | MNIST |
| Task Type | Multi-class Image Classification |
| Number of Classes | 10 (digits 0 through 9) |
| Training Samples | 60,000 |
| Test Samples | 10,000 |
| Total Samples | 70,000 |
| Image Dimensions | 28 × 28 pixels |
| Color Space | Grayscale |
| Pixel Value Range | 0 to 255 (uint8) |
| Total Features per Image | 784 pixels |

### Data Source
The dataset is loaded directly from `tensorflow.keras.datasets.mnist`, which provides pre-split train and test sets. The training set was originally collected from approximately 250 writers, with a 60/40 split from SD-1 (Census Bureau employees) and SD-3 (high school students).

---

## 2. Data Structure & Types

### Tensor Shapes

```
X_train : (60000, 28, 28)   — uint8
y_train : (60000,)           — uint8  
X_test  : (10000, 28, 28)   — uint8
y_test  : (10000,)           — uint8
```

### Data Type Analysis

| Array | dtype | Pixel Min | Pixel Max | Mean | Std Dev |
|---|---|---|---|---|---|
| X_train | uint8 | 0 | 255 | 33.32 | 78.57 |
| X_test | uint8 | 0 | 255 | 33.79 | 79.17 |
| y_train | uint8 | 0 | 9 | 4.45 | 2.89 |
| y_test | uint8 | 0 | 9 | 4.44 | 2.89 |

**Observation:** The low mean pixel value (≈33 out of 255) indicates that most pixels in the images are background (black). This is characteristic of MNIST where digits occupy only a small central region of each image. The high standard deviation (≈78) reflects the bimodal nature of pixel values — either near 0 (background) or near 255 (digit strokes).

---

## 3. Class Distribution Analysis

### Training Set Class Distribution

| Digit | Count | Percentage | Class Balance |
|---|---|---|---|
| 0 | 5,923 | 9.87% | ✅ Balanced |
| 1 | 6,742 | 11.24% | ✅ Balanced |
| 2 | 5,958 | 9.93% | ✅ Balanced |
| 3 | 6,131 | 10.22% | ✅ Balanced |
| 4 | 5,842 | 9.74% | ✅ Balanced |
| 5 | 5,421 | 9.04% | ✅ Balanced |
| 6 | 5,918 | 9.86% | ✅ Balanced |
| 7 | 6,265 | 10.44% | ✅ Balanced |
| 8 | 5,851 | 9.75% | ✅ Balanced |
| 9 | 5,949 | 9.92% | ✅ Balanced |

### Test Set Class Distribution

| Digit | Count | Percentage |
|---|---|---|
| 0 | 980 | 9.80% |
| 1 | 1,135 | 11.35% |
| 2 | 1,032 | 10.32% |
| 3 | 1,010 | 10.10% |
| 4 | 982 | 9.82% |
| 5 | 892 | 8.92% |
| 6 | 958 | 9.58% |
| 7 | 1,028 | 10.28% |
| 8 | 974 | 9.74% |
| 9 | 1,009 | 10.09% |

**Observation:** MNIST is a nearly balanced dataset. The class with the most samples (digit '1': 6,742) has only ~24% more samples than the least frequent class (digit '5': 5,421). This imbalance is mild and does not require resampling or class-weighting techniques. Both train and test distributions are consistent, validating the representativeness of the test split.

---

## 4. Missing Value & Duplicate Analysis

### Missing Values

| Split | Missing Pixels | Status |
|---|---|---|
| Training Set | 0 | ✅ No missing values |
| Test Set | 0 | ✅ No missing values |

**Observation:** MNIST contains zero missing values. All 70,000 × 784 = 54,880,000 pixel values are complete. This is expected for a curated benchmark dataset. No imputation strategy is required.

### Duplicate Analysis

| Analysis | Value |
|---|---|
| Sample size checked | 10,000 |
| Duplicate images found | ~0 |
| Exact pixel duplicates | Extremely rare |

**Observation:** Near-zero duplicates exist in MNIST. The dataset consists of 70,000 unique handwriting samples from hundreds of different writers. Since each sample captures individual handwriting variation, exact pixel-level duplicates are virtually nonexistent. No deduplication step is required.

---

## 5. Memory Usage

| Dataset | Raw Size | Float32 Size |
|---|---|---|
| Training Images | ~45.1 MB (uint8) | ~180.4 MB (float32) |
| Test Images | ~7.5 MB (uint8) | ~30.1 MB (float32) |
| Training Labels | ~58.6 KB | — |
| Test Labels | ~9.8 KB | — |
| **Total (float32)** | — | **~210.5 MB** |

**Observation:** MNIST is small enough to fit entirely in RAM on any modern machine. Even the float32 expanded version (after normalization) requires only ~210 MB, which is well within the capability of systems with 8 GB+ RAM. No batch loading from disk is required, though the CNN training pipeline uses data generators for augmentation.

---

## 6. Pixel Intensity Analysis

### Distribution Characteristics

- **Background pixels (value = 0):** ~80% of all pixels
- **Foreground pixels (value > 0):** ~20% of all pixels
- **Pixel mean:** 33.32 / 255 ≈ **0.1307** (normalized)
- **Pixel standard deviation:** 78.57 / 255 ≈ **0.3081** (normalized)
- **Distribution shape:** Strongly bimodal (zero-inflated)

### Observations by Region

The 28×28 image grid can be segmented into three zones:

| Region | Pixel Rows/Cols | Typical Intensity | Significance |
|---|---|---|---|
| Border / Margin | 0-2, 25-27 | ≈ 0 (black) | Background only, no information |
| Transition Zone | 3-6, 21-24 | 0-50 | Low signal, occasional ink edges |
| Central Zone | 7-20 | Variable (0-255) | Primary discriminative region |

**Key Finding:** The central 14×14 pixel region (rows 7-20, cols 7-20) contains the overwhelming majority of discriminative information. The outer border pixels are almost universally zero. This has two implications:
1. **Dimensionality reduction** via PCA retains most variance with far fewer components.
2. **CNN architectures** with receptive fields covering the central region are optimal.

---

## 7. Average Digit Images

Computing the per-class average image (mean over all samples of a digit) reveals the typical stroke structure for each digit.

| Digit | Key Structural Property | Common Confusion Partners |
|---|---|---|
| 0 | Oval loop, thick strokes | 6, 8, 9 |
| 1 | Thin vertical stroke | 7 (angular variant) |
| 2 | Curved top + diagonal + horizontal base | 3 (curved ending) |
| 3 | Two horizontal curves | 8 (closed loops), 2 |
| 4 | Diagonal + vertical + horizontal | 9 (curved top) |
| 5 | Horizontal + curved bottom | 6 (closed loop), 3 |
| 6 | Curved top + closed loop at bottom | 0, 8 |
| 7 | Horizontal top + diagonal stroke | 1 (simple style) |
| 8 | Double-loop structure | 3, 6, 9 |
| 9 | Closed circle top + tail | 4, 7 |

**Observation:** The average images show clear digit shapes, confirming that within-class variation is relatively low. Digits 1 and 7 have the most distinct average shapes. Digits 3, 5, and 8 show overlapping average structures, which explains why these classes tend to have slightly lower per-class accuracy in ML models.

---

## 8. Pixel Variance Analysis

### Per-Class Variance Maps

Variance maps identify pixels with the highest within-class variability — these pixels carry the most class-discriminative information.

**High-variance pixel locations by digit:**

| Digit | High Variance Region | Interpretation |
|---|---|---|
| 0 | Interior hole, left/right curves | Writing style variation in oval shape |
| 1 | Horizontal position (left/right lean) | Slant variation in vertical stroke |
| 2 | Bottom curve region | Open vs. closed loop variants |
| 3 | Middle connection point | Gap size variation |
| 4 | Top-left diagonal | Closed vs. open 4 |
| 5 | Bottom loop curvature | Round vs. angular bottom |
| 6 | Top curve length | Long vs. short descending curve |
| 7 | Crossbar presence | With/without horizontal crossbar |
| 8 | Middle constriction | Tight vs. loose figure-8 |
| 9 | Tail direction | Left vs. right-curving tail |

**Global Variance Map Insight:** The top-left and bottom-right corners of the 28×28 grid have near-zero variance across all classes, confirming they are pure background. Maximum variance is concentrated in rows 7-21, cols 6-22.

---

## 9. Pixel Density Analysis

Pixel density is defined as the fraction of pixels above a threshold (0.1 after normalization), representing the ink coverage ratio.

### Per-Class Ink Density Statistics

| Digit | Mean Density | Std Dev | Notes |
|---|---|---|---|
| 0 | ~0.28 | 0.05 | High — oval shape occupies much space |
| 1 | ~0.09 | 0.03 | Very low — single thin stroke |
| 2 | ~0.22 | 0.04 | Medium — S-curve with base |
| 3 | ~0.21 | 0.04 | Medium — two arcs |
| 4 | ~0.23 | 0.04 | Medium — crossed structure |
| 5 | ~0.22 | 0.05 | Medium — horizontal + arc |
| 6 | ~0.27 | 0.05 | High — loop + curve |
| 7 | ~0.14 | 0.03 | Low-medium — two strokes |
| 8 | ~0.32 | 0.05 | Highest — double loop |
| 9 | ~0.26 | 0.05 | High — loop + tail |

**Key Finding:** Pixel density is a discriminative feature, particularly for distinguishing digit '1' (lowest density ~0.09) from digit '8' (highest density ~0.32). However, density alone is insufficient for accurate classification — spatial structure is critical.

---

## 10. Correlation Analysis

### Pixel-Pixel Correlation in Central Region

Analysis of the central 14×14 pixel region reveals:

- **Adjacent pixels are strongly positively correlated** (r ≈ 0.6-0.9) due to stroke continuity
- **Distant pixels within the digit region show moderate correlation** (r ≈ 0.2-0.5)
- **Border-to-center correlations are near zero** (r ≈ 0.0-0.1)
- **Overall correlation structure is block-diagonal**, reflecting the localized nature of digit strokes

**Implication for Feature Engineering:** High pixel-pixel correlation justifies dimensionality reduction. PCA with 50-100 components captures >90% of variance in the dataset, enabling efficient training of sklearn models without sacrificing much information. CNN architectures naturally exploit local correlations through convolutional filters.

---

## 11. Key EDA Observations

### Summary of Critical Findings

1. **Balanced Classes:** MNIST has near-uniform class distribution (9-11% per class). No class imbalance techniques needed.

2. **Clean Data:** Zero missing values, negligible duplicates. Pre-processing burden is minimal.

3. **Bimodal Pixel Distribution:** ~80% of pixels are zero (background). After normalization, the dataset mean is ~0.1307 — important for batch normalization layers.

4. **Spatial Locality:** Discriminative information is concentrated in the central 14×14 region. Border pixels contribute noise and redundant features.

5. **Within-Class Variation:** Each digit has moderate intra-class variance driven by writing style, slant, stroke thickness, and proportions.

6. **Confusable Classes:** Digit pairs (3,5), (4,9), (7,1), and (3,8) are most frequently confused due to structural similarity.

7. **Low Dimensionality After PCA:** 87 PCA components capture 90% of variance in training set. Full 784-D features are heavily redundant.

8. **Small Dataset:** 70,000 images × 28×28 = manageable. Entire dataset fits in RAM as float32 (~210 MB).

---

## 12. Implications for Modeling

| EDA Finding | Modeling Implication |
|---|---|
| Balanced classes | No need for SMOTE/oversampling; standard cross-entropy loss is appropriate |
| No missing values | No imputation layer needed in pipeline |
| High spatial correlation | CNNs outperform flat classifiers; local filters capture stroke patterns |
| Bimodal pixel distribution | Normalization to [0,1] or [-1,1] is sufficient; no complex scaling needed |
| Confusable pairs (3,5), (4,9) | Per-class metrics important; macro-average can mask weak classes |
| Central 14×14 active region | CNN pooling layers can reduce spatial dimensions efficiently |
| ~80% zero pixels | Sparse representation could accelerate sklearn models |
| Low intrinsic dimensionality | PCA preprocessing beneficial for LR, KNN, SVM |

### Recommended Preprocessing Pipeline

Based on EDA findings, the following pipeline is recommended:

```
Raw Images (60000, 28, 28, uint8)
    ↓ Normalize: ÷ 255 → float32 [0, 1]
    ↓ Reshape for CNN: (60000, 28, 28, 1)
    ↓ Flatten for sklearn: (60000, 784)
    ↓ Train/Validation Split: 54000/6000 (stratified)
    ↓ Data Augmentation (CNN only): rotation ±10°, zoom ±10%, shift ±10%
```

---

*Report generated by ML Engineering Team | Handwritten Digit Recognition System v1.0.0*
