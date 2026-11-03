# 🍄 Smart Packaging & Shelf-Life Prediction of White Button Mushrooms (Agaricus bisporus)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-CUDA%20%7C%20Kaggle%20T4-orange.svg)]()
[![Model](https://img.shields.io/badge/Backbone-Swin--T%20%7C%20ResNet50-purple.svg)]()

> **Deep Learning and Multimodal Computer Vision Framework for Spoilage Monitoring and Remaining Shelf Life (RSL) Prediction of Active Bio-Nanocomposite Packaged Mushrooms.**

---

## 📌 Repository Structure & Modular Architecture

To maintain maximum code clarity and independence, the project is structured into **modular sub-projects and integrated notebooks**:

```text
Mushroom-SmartPackaging-DL/
│
├── 📂 1_Quality_Classification/     # Phase 1: 4-Class Spoilage Classification & Grad-CAM
│   ├── dataset.py                  # PyTorch Dataset + OpenCV LAB-CLAHE Preprocessing
│   ├── models.py                   # ResNet50 & Swin-T Architectures
│   ├── train.py                    # Two-stage Training Engine (Warmup + Fine-Tuning)
│   ├── evaluate.py                 # Test Evaluation & Confusion Matrix
│   ├── explainability.py           # Grad-CAM Heatmap Generation
│   ├── kaggle_mushroom_pipeline.ipynb # Ready-to-run Kaggle GPU Notebook
│   └── README.md                   # Phase 1 Documentation
│
├── 📂 2_Shelf_Life_Regression/      # Phase 2: Multimodal Remaining Shelf Life (RSL) Prediction
│   ├── dataset.py                  # Continuous RSL Dataset + Heavy Augmentation Pipeline
│   ├── models.py                   # Multimodal Swin-T & ResNet50 (Vision + Treatment Fusion)
│   ├── train.py                    # Huber Loss Regression Training Engine
│   ├── kaggle_mushroom_rsl_pipeline.ipynb # Ready-to-run Kaggle GPU Notebook
│   ├── kaggle-mushroom-rsl-pipeline-results.ipynb # Executed notebook with full outputs
│   └── README.md                   # Phase 2 Documentation
│
├── 📂 notebooks/                    # End-to-End Integrated Pipelines
│   ├── kaggle_mushroom_end2end_pipeline.ipynb                # Unified pipeline with domain transfer
│   ├── kaggle-mushroom-end2end-pipeline-result.ipynb         # Executed End-to-End notebook with outputs
│   ├── kaggle_mushroom_5fold_cross_validation.ipynb          # Sample-ID Group 5-Fold Cross-Validation pipeline
│   ├── kaggle-mushroom-5fold-cross-validation-aresults.ipynb # Executed 5-Fold benchmark with outputs
│   └── kaggle_mushroom_5fold_cross_validation_enhanced.ipynb # Enhanced 5-Fold with TTA & Ensemble
│
├── 📂 assets/                       # Performance Curves, Confusion Matrices & Heatmaps
│   ├── training_curves.png
│   ├── cm_resnet50.png
│   ├── cm_swin_t.png
│   ├── gradcam_explainability.png
│   ├── rsl_training_curves.png
│   ├── rsl_actual_vs_pred_resnet50.png
│   ├── rsl_actual_vs_pred_swin_t.png
│   ├── rsl_test_samples_predictions.png
│   ├── phase1_5fold_accuracy_comparison.png
│   └── phase2_5fold_rsl_diagnostics.png
│
├── splits.json                     # Deterministic Single Split (16 Train / 3 Val / 3 Test)
├── splits_cv5.json                 # Sample-ID Group 5-Fold Cross-Validation Partition Plan
├── requirements.txt                # Unified Project Dependencies
├── LICENSE                         # MIT Open Source License
└── README.md                       # Main Repository Documentation
```

---

## 🔬 Experimental Framework

### Active Packaging Formulations:
* **Control:** Standard packaging without active additives (Baseline spoilage onset: **Day 7**).
* **1SKEO.2CEO:** Active packaging with 1:2 Savory/Clove Essential Oil formulation (Preserved until: **Day 20**).
* **2SKEO.1CEO:** Active packaging with 2:1 Savory/Clove Essential Oil formulation (Preserved until: **Day 20**).

### Zero Data-Leakage Partitioning:
All experiments strictly partition images by physical **Sample ID (1 to 22)** rather than image-level shuffling:

1. **Deterministic Single Split (`splits.json`):**
   * **Training Set:** 16 Sample IDs (72.7% - 576 images)
   * **Validation Set:** 3 Sample IDs (13.6% - 108 images: IDs 8, 9, 18)
   * **Held-Out Test Set:** 3 Sample IDs (13.6% - 108 images: IDs 1, 4, 21)

2. **Sample-ID Group 5-Fold Cross-Validation (`splits_cv5.json`):**
   * **Fold 0:** Test IDs: `[3, 6, 16, 22]` (144 images) | Val: `[20, 21]` | Train: 16 packs
   * **Fold 1:** Test IDs: `[10, 13, 17, 20]` (144 images) | Val: `[21, 22]` | Train: 16 packs
   * **Fold 2:** Test IDs: `[7, 14, 15, 19]` (144 images) | Val: `[21, 22]` | Train: 16 packs
   * **Fold 3:** Test IDs: `[2, 5, 11, 12, 18]` (180 images) | Val: `[21, 22]` | Train: 15 packs
   * **Fold 4:** Test IDs: `[1, 4, 8, 9, 21]` (180 images) | Val: `[20, 22]` | Train: 15 packs
   * **Total Out-of-Fold Coverage:** 100% of all 22 physical packs (792 images) are evaluated as unseen test observations across the 5 folds. Reports $\text{Mean} \pm \text{Std}$ with paired Student's t-test hypothesis verification.

---

## 🧠 Multimodal Shelf-Life Fusion Architecture

```
                                  [ Input Image (224x224x3) ]
                                              │
                              ┌───────────────┴───────────────┐
                              ▼                               ▼
                      [ ResNet50 (CNN) ]           [ Swin-T (ViT) ]
                              │                               │
                              ▼                               ▼
                       (2048-dim Vector)               (768-dim Vector)
                              │                               │
[ Treatment Metadata ]        │                               │
   (One-Hot: 3-dim)           │                               │
          │                   │                               │
          ▼                   │                               │
[ Linear + LayerNorm ] ───────┴───────────────┬───────────────┘
   (32-dim Vector)                            │
                                              ▼
                              [ Multimodal Concatenation ]
                                  (800-dim for Swin-T)
                                              │
                                              ▼
                               [ Deep Regression MLP Head ]
                                [ LayerNorm + GELU + Drop ]
                                              │
                                              ▼
                            [ Predicted Shelf Life (RSL Days) ]
```

---

## 📊 Summary of Benchmark Results

### 1. Biological Quality Classification (Test Set)

| Architecture | Paradigm | Top-1 Accuracy | Macro Precision | Macro Recall | Macro F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ResNet-50** | Classic CNN | 84.26% | 0.851 | 0.843 | 0.845 |
| **Swin-T** | Hierarchical ViT | **93.52%** | **0.938** | **0.935** | **0.936** |

### 2. Remaining Shelf Life (RSL) Multimodal Regression (Held-Out Test Set)

| Architecture | Model Input | MAE (Days) | RMSE (Days) | $R^2$ Score | MAPE (%) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Multimodal ResNet50** | Image + Packaging Metadata | 1.11 d | 2.36 d | 0.9014 | 14.49% |
| **Multimodal Swin-T** | Image + Packaging Metadata | **1.05 d** | **2.22 d** | **0.9132** | **13.81%** |

### 3. Sample-ID Group 5-Fold Cross-Validation Benchmark (Strict Biological Independence)
To ensure generalizability across all 22 physical biological packages (eliminating single-split sample selection bias), deterministic 5-fold cross-validation was conducted:

#### Phase 1: 5-Fold Quality Classification Statistical Benchmark
| Metric | ResNet-50 (Mean ± Std) | Swin-T (Mean ± Std) | Paired T-test ($p$-value) | Significance |
| :--- | :---: | :---: | :---: | :---: |
| **Accuracy (%)** | 85.06 ± 3.89 | **88.92 ± 4.13** | 0.3335 | Not Significant ($ns$) |
| **Macro F1-Score (%)** | 85.42 ± 3.98 | **89.04 ± 4.31** | 0.3897 | Not Significant ($ns$) |
| **Weighted F1-Score (%)** | 85.06 ± 3.93 | **88.88 ± 4.16** | 0.3508 | Not Significant ($ns$) |
| **Macro Precision (%)** | 86.25 ± 3.81 | **90.13 ± 3.84** | 0.3019 | Not Significant ($ns$) |
| **Macro Recall (%)** | 85.16 ± 4.03 | **88.89 ± 4.39** | 0.3844 | Not Significant ($ns$) |
| **Log-Loss** | 0.39 ± 0.08 | **0.31 ± 0.09** | 0.3427 | Not Significant ($ns$) |

#### Phase 2: 5-Fold Remaining Shelf Life (RSL) Regression Statistical Benchmark
| Metric | ResNet-50 (Mean ± Std) | Swin-T (Mean ± Std) | Paired T-test ($p$-value) | Significance |
| :--- | :---: | :---: | :---: | :---: |
| **MAE (Days)** | **1.235 ± 0.061** | 1.550 ± 0.165 | **0.0199** | **Statistically Significant (*)** |
| **RMSE (Days)** | **2.137 ± 0.119** | 2.611 ± 0.239 | **0.0142** | **Statistically Significant (*)** |
| **$R^2$ Score** | **0.919 ± 0.009** | 0.879 ± 0.023 | **0.0218** | **Statistically Significant (*)** |
| **MAPE (%)** | **16.504 ± 0.828** | 19.612 ± 2.170 | **0.0236** | **Statistically Significant (*)** |
| **MSE ($\text{Days}^2$)** | **4.580 ± 0.517** | 6.873 ± 1.324 | **0.0218** | **Statistically Significant (*)** |

> **Key Finding:** While Vision Transformers (Swin-T) exhibit a slight edge in discrete feature categorization, CNN architectures (ResNet-50) demonstrate statistically significant superior stability ($p < 0.05$) and consistency (3× lower variance across biological packages) for continuous shelf-life regression.

#### 4. Enhanced 5-Fold Pipeline with TTA & Ensemble
The enhanced notebook (`kaggle_mushroom_5fold_cross_validation_enhanced.ipynb`) introduces:
* **4-View Test-Time Augmentation (TTA):** Dihedral invariant averaging over rotations and reflections.
* **Cross-Architecture Ensemble:** Blends CNN local texture representations with ViT self-attention distributions ($0.5/0.5$ in classification, $0.6/0.4$ in RSL regression).

---

## 📈 Visual Results

### Biological Spoilage Classification (Phase 1)
![Training Curves](assets/training_curves.png)

#### Test Set Confusion Matrices (Classification)
| ResNet50 (86.11% Test) | Swin Transformer (91.67% Test) |
| :---: | :---: |
| ![CM ResNet50](assets/cm_resnet50.png) | ![CM Swin-T](assets/cm_swin_t.png) |

#### Explainability: Defect Attention vs. Specular Glare (Grad-CAM)
![Grad-CAM](assets/gradcam_explainability.png)
*Swin Transformer effectively bypasses plastic wrap reflections and focuses exclusively on localized browning patches on the mushroom cap.*

### Multimodal Remaining Shelf Life (RSL) Regression (Phase 2)
![RSL Training Curves](assets/rsl_training_curves.png)

#### Actual vs. Predicted RSL on Unseen Test Samples (IDs: 1, 4, 21)
| Multimodal ResNet50 ($R^2=0.901$) | Multimodal Swin-T ($R^2=0.913$) |
| :---: | :---: |
| ![Actual vs Pred ResNet50](assets/rsl_actual_vs_pred_resnet50.png) | ![Actual vs Pred Swin-T](assets/rsl_actual_vs_pred_swin_t.png) |

#### Qualitative Multi-Treatment Test Inference
![Test Predictions](assets/rsl_test_samples_predictions.png)

### 5-Fold Cross-Validation Statistical Diagnostics
| Phase 1: 5-Fold Accuracy per Fold | Phase 2: Pooled 5-Fold RSL Error Distributions |
| :---: | :---: |
| ![5-Fold Accuracy](assets/phase1_5fold_accuracy_comparison.png) | ![5-Fold RSL Diagnostics](assets/phase2_5fold_rsl_diagnostics.png) |

---

## 🚀 Quick Start

### 1. Installation
```bash
git clone https://github.com/<your-username>/Mushroom-SmartPackaging-DL.git
cd Mushroom-SmartPackaging-DL
pip install -r requirements.txt
```

### 2. Run Phase 1 (Quality Classification)
```bash
cd 1_Quality_Classification
python train.py --model swin_t --epochs 35 --batch-size 16
```

### 3. Run Phase 2 (Shelf Life Regression)
```bash
cd 2_Shelf_Life_Regression
python train.py --model swin_t --epochs 35 --batch-size 16
```

### 4. Interactive Kaggle Notebooks (GPU Accelerated)
* **Classification & Grad-CAM:** Open `1_Quality_Classification/kaggle_mushroom_pipeline.ipynb` on Kaggle.
* **Shelf Life Regression:** Open `2_Shelf_Life_Regression/kaggle_mushroom_rsl_pipeline.ipynb` on Kaggle.

---

## 📄 License & Attribution
This project is open-source under the [MIT License](LICENSE).
Feel free to star ⭐ this repository if it aids your research or application.
