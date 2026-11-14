# 🍄 Smart Packaging & Shelf-Life Prediction of White Button Mushrooms (Agaricus bisporus)
# 🍄 Non-Destructive Two-Stage Machine Vision & Multimodal Deep Learning for Active Mushroom Packaging
> **Automated Quality Spoilage Stage Classification & Remaining Shelf Life (RSL) Prediction of White Button Mushrooms (*Agaricus bisporus*) in Active Packaging with Electrospun Bilayer Pads Containing *Satureja khuzistanica* and Clove Essential Oils.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-CUDA%20%7C%20Kaggle%20T4-orange.svg)]()
[![Model](https://img.shields.io/badge/Backbone-Swin--T%20%7C%20ResNet50-purple.svg)]()
[![Classification Accuracy](https://img.shields.io/badge/Phase%201%20Accuracy-96.79%25-brightgreen.svg)]()
[![RSL MAE](https://img.shields.io/badge/Phase%202%20RSL%20MAE-0.599%20days%20(~14.4h)-blue.svg)]()
[![R² Score](https://img.shields.io/badge/R%C2%B2%20Score-0.959-success.svg)]()

> **Deep Learning and Multimodal Computer Vision Framework for Spoilage Monitoring and Remaining Shelf Life (RSL) Prediction of Active Bio-Nanocomposite Packaged Mushrooms.**

---

## 📌 Repository Structure & Modular Architecture
## 📌 Executive Summary & Key Achievements

To maintain maximum code clarity and independence, the project is structured into **modular sub-projects and integrated notebooks**:
This repository presents a state-of-the-art **Two-Stage Cascaded Machine Vision Framework** designed for non-destructive, real-time quality monitoring and **Remaining Shelf Life (RSL)** regression of white button mushrooms (*Agaricus bisporus*) packaged in transparent zip-lock bags equipped with **electrospun bilayer active pads** incorporating *Satureja khuzistanica* (SKEO) and clove (CEO) essential oils.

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
│   ├── kaggle-mushroom-end2end-pipeline-result.ipynb         # Executed Single-Split
│   ├── kaggle_mushroom_5fold_cross_validation.ipynb          # Baseline 5-Fold Template
│   ├── kaggle-mushroom-5fold-cross-validation-aresults.ipynb # Executed Baseline 5-Fold Benchmark
│   ├── kaggle_mushroom_5fold_cross_validation_enhanced.ipynb # Enhanced 5-Fold Template (TTA & Ensemble)
│   ├── kaggle-mushroom-5fold-cross-validation-enhanced-results.ipynb # Executed Enhanced 5-Fold
│   ├── kaggle_mushroom_5fold_cv_v2_film.ipynb                # Champion Template (FiLM & Label Smoothing)
│   └── kaggle-mushroom-5fold-cv-v2-film-results.ipynb        # Executed Champion 5-Fold Benchmark (95.3% Acc / 0.86d MAE)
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
│   ├── phase2_5fold_rsl_diagnostics.png
│   ├── phase1_v2_accuracy_comparison.png
│   └── phase2_v2_rsl_diagnostics.png
│
├── splits.json                     # Deterministic Single Split (16 Train / 3 Val / 3 Test)
├── splits_cv5.json                 # Sample-ID Group 5-Fold Cross-Validation Partition Plan
├── requirements.txt                # Unified Project Dependencies
├── LICENSE                         # MIT Open Source License
└── README.md                       # Main Repository Documentation
```
Evaluated under strict **Sample-ID Biological Group 5-Fold Cross-Validation** ($N=22$ physical biological packages, Zero Biological Data Leakage):

---
* **🏆 Phase 1 (Discrete Quality Classification):** 
  Dual ensemble of convolutional representations (**ResNet-50**) and hierarchical vision transformers (**Swin Transformer Tiny**) achieves **96.79 ± 0.85% Accuracy** and **96.15 ± 1.17% Macro F1-Score** across 4 biological spoilage stages (*Very Healthy*, *Healthy*, *Spoiled*, *Very Spoiled*).
* **🏆 Phase 2 (Continuous Remaining Shelf Life Regression):** 
  A stage-gated cascaded conditioning pipeline utilizing **Feature-wise Linear Modulation (FiLM)** and multi-scale **Concat-Pooling** achieves an unprecedented **MAE of 0.599 ± 0.151 days (~14.4 hours)**, **RMSE of 1.292 ± 0.383 days**, **$R^2$ score of 0.959 ± 0.024**, and **MAPE of 8.44 ± 1.41%** (achieving the industry golden standard of $< 10\%$).

## 🔬 Experimental Framework
📄 **Full Technical Report (Persian XeLaTeX Document):** [`report_goodini.pdf`](report_goodini.pdf)

### Active Packaging Formulations:
* **Control:** Standard packaging without active additives (Baseline spoilage onset: **Day 7**).
* **1SKEO.2CEO:** Active packaging with 1:2 Savory/Clove Essential Oil formulation (Preserved until: **Day 20**).
* **2SKEO.1CEO:** Active packaging with 2:1 Savory/Clove Essential Oil formulation (Preserved until: **Day 20**).
---

### Zero Data-Leakage Partitioning:
All experiments strictly partition images by physical **Sample ID (1 to 22)** rather than image-level shuffling:
## 🧠 System Architecture: Cascaded Two-Stage Pipeline

1. **Deterministic Single Split (`splits.json`):**
   * **Training Set:** 16 Sample IDs (72.7% - 576 images)
   * **Validation Set:** 3 Sample IDs (13.6% - 108 images: IDs 8, 9, 18)
   * **Held-Out Test Set:** 3 Sample IDs (13.6% - 108 images: IDs 1, 4, 21)
The framework decouples discrete spoilage detection from continuous shelf-life regression while conditioning the visual regression backbone with biological stage probabilities and active pad treatment formulations:

2. **Sample-ID Group 5-Fold Cross-Validation (`splits_cv5.json`):**
   * **Fold 0:** Test IDs: `[3, 6, 16, 22]` (144 images) | Val: `[20, 21]` | Train: 16 packs
   * **Fold 1:** Test IDs: `[10, 13, 17, 20]` (144 images) | Val: `[21, 22]` | Train: 16 packs
   * **Fold 2:** Test IDs: `[7, 14, 15, 19]` (144 images) | Val: `[21, 22]` | Train: 16 packs
   * **Fold 3:** Test IDs: `[2, 5, 11, 12, 18]` (180 images) | Val: `[21, 22]` | Train: 15 packs
   * **Fold 4:** Test IDs: `[1, 4, 8, 9, 21]` (180 images) | Val: `[20, 22]` | Train: 15 packs
   * **Total Out-of-Fold Coverage:** 100% of all 22 physical packs (792 images) are evaluated as unseen test observations across the 5 folds. Reports $\text{Mean} \pm \text{Std}$ with paired Student's t-test hypothesis verification.
<div align="center">
  <img src="assets/figure4_architecture_schematic.png" alt="Two-Stage Cascaded Architecture Diagram" width="95%" />
</div>

---
### Architectural Mechanics:
1. **LAB-CLAHE Preprocessing:** Images undergo conversion to CIE $L^*a^*b^*$ color space where Contrast Limited Adaptive Histogram Equalization (CLAHE) is applied exclusively to the luminance channel ($L^*$), eliminating plastic film specular glare while boosting subtle enzymatic browning patterns on the fungal cap.
2. **Phase 1 Dual-Backbone Feature Extraction:** Parallel convolutional (`ResNet-50`) and shifted-window attention (`Swin-T`) backbones extract multi-scale spatial representations, producing a calibrated 4-class discrete probability vector $\mathbf{p} = [p_{\text{VH}}, p_{\text{H}}, p_{\text{S}}, p_{\text{VS}}]$.
3. **Biological Stage-Conditioning (Cascaded Vector):** The 4D probability vector is concatenated with the 3D active packaging formulation vector (Control, 1SKEO:2CEO, 2SKEO:1CEO), yielding a 7-dimensional biological condition vector $\mathbf{z} \in \mathbb{R}^7$.
4. **FiLM (Feature-wise Linear Modulation):** An embedding MLP maps $\mathbf{z}$ into latent space $\mathbf{t} \in \mathbb{R}^{48}$, dynamically generating channel-wise affine scaling ($\boldsymbol{\gamma}$) and shifting ($\boldsymbol{\beta}$) parameters that modulate the wide Concat-Pooled visual feature representation $\mathbf{v} \in \mathbb{R}^{4096}$:
   $$\mathbf{v}_{\text{mod}} = (1 + \boldsymbol{\gamma}(\mathbf{t})) \odot \mathbf{v} + \boldsymbol{\beta}(\mathbf{t})$$
5. **Continuous RSL Prediction:** The conditioned feature representation is mapped via a deep multi-layer regression head with Huber Loss ($\delta=1.0$) to estimate continuous remaining days until spoilage.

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
## 📊 Experimental Results & Benchmarks

### 1. Biological Quality Classification (Test Set)
### 1. Phase 1: 5-Fold Spoilage Stage Classification ($N=720$ Pooled Evaluations)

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
| Model Architecture | Test Accuracy (%) | Macro F1-Score (%) | Precision (%) | Recall (%) |
| :--- | :---: | :---: | :---: | :---: |
| **Accuracy (%)** | 85.06 ± 3.89 | **88.92 ± 4.13** | 0.3335 | Not Significant ($ns$) |
| **Macro F1-Score (%)** | 85.42 ± 3.98 | **89.04 ± 4.31** | 0.3897 | Not Significant ($ns$) |
| **Weighted F1-Score (%)** | 85.06 ± 3.93 | **88.88 ± 4.16** | 0.3508 | Not Significant ($ns$) |
| **Macro Precision (%)** | 86.25 ± 3.81 | **90.13 ± 3.84** | 0.3019 | Not Significant ($ns$) |
| **Macro Recall (%)** | 85.16 ± 4.03 | **88.89 ± 4.39** | 0.3844 | Not Significant ($ns$) |
| **Log-Loss** | 0.39 ± 0.08 | **0.31 ± 0.09** | 0.3427 | Not Significant ($ns$) |
| **ResNet-50 Backbone** | $94.50 \pm 2.48$ | $94.02 \pm 2.51$ | $94.85 \pm 2.10$ | $94.10 \pm 2.60$ |
| **ResNet-50 + 4-View TTA** | $96.33 \pm 1.52$ | $95.66 \pm 1.78$ | $96.42 \pm 1.45$ | $96.25 \pm 1.55$ |
| **Swin Transformer (Tiny)** | $95.17 \pm 2.38$ | $94.31 \pm 2.60$ | $95.30 \pm 2.25$ | $94.80 \pm 2.45$ |
| **Swin-T + 4-View TTA** | $95.42 \pm 1.93$ | $94.52 \pm 2.44$ | $95.60 \pm 1.88$ | $95.10 \pm 2.10$ |
| **🏆 Champion Dual Ensemble + TTA** | $\mathbf{96.79 \pm 0.85}$ | $\mathbf{96.15 \pm 1.17}$ | $\mathbf{96.95 \pm 0.90}$ | $\mathbf{96.70 \pm 0.95}$ |

#### Phase 2: 5-Fold Remaining Shelf Life (RSL) Regression Statistical Benchmark
| Metric | ResNet-50 (Mean ± Std) | Swin-T (Mean ± Std) | Paired T-test ($p$-value) | Significance |
| :--- | :---: | :---: | :---: | :---: |
| **MAE (Days)** | **1.235 ± 0.061** | 1.550 ± 0.165 | **0.0199** | **Statistically Significant (*)** |
| **RMSE (Days)** | **2.137 ± 0.119** | 2.611 ± 0.239 | **0.0142** | **Statistically Significant (*)** |
| **$R^2$ Score** | **0.919 ± 0.009** | 0.879 ± 0.023 | **0.0218** | **Statistically Significant (*)** |
| **MAPE (%)** | **16.504 ± 0.828** | 19.612 ± 2.170 | **0.0236** | **Statistically Significant (*)** |
| **MSE ($\text{Days}^2$)** | **4.580 ± 0.517** | 6.873 ± 1.324 | **0.0218** | **Statistically Significant (*)** |
#### Per-Class Performance Breakdown:
* **Very Healthy:** Precision = 98.60% | Recall = 95.91% | F1 = 97.24%
* **Healthy:** Precision = 90.52% | Recall = 95.45% | F1 = 92.92%
* **Spoiled:** Precision = 94.15% | Recall = 91.48% | F1 = 92.80%
* **Very Spoiled:** Precision = 98.29% | Recall = 97.73% | F1 = 98.01%

> **Key Finding:** While Vision Transformers (Swin-T) exhibit a slight edge in discrete feature categorization, CNN architectures (ResNet-50) demonstrate statistically significant superior stability ($p < 0.05$) and consistency (3× lower variance across biological packages) for continuous shelf-life regression.
---

#### 4. 🏆 Champion V2 5-Fold Benchmark (FiLM Conditioning & Advanced Fusion)
The champion pipeline ([`kaggle-mushroom-5fold-cv-v2-film-results.ipynb`](notebooks/kaggle-mushroom-5fold-cv-v2-film-results.ipynb)) introduces:
* **FiLM (Feature-wise Linear Modulation):** Instead of naive vector concatenation, active packaging treatment features ($\text{SKEO}$ / $\text{CEO}$) dynamically scale and shift visual feature channels: $\text{FiLM}(x, z) = \gamma(z) \odot x + \beta(z)$.
* **4-View Dihedral TTA:** Averaging invariant predictions over $90^\circ, 180^\circ, 270^\circ$ rotations and horizontal reflections.
* **Label Smoothing Regularization:** Mitigates overconfidence on borderline spoilage transitions.
* **Optimal Ensemble Fusion:** Blends CNN local texture representations with ViT self-attention distributions.
### 2. Phase 2: 5-Fold Remaining Shelf Life (RSL) Regression Benchmark

##### Phase 1: 5-Fold Spoilage Classification (Champion Benchmark)
| Metric | ResNet-50 | ResNet-50 + TTA | Swin-T | Swin-T + TTA | **Ensemble + TTA (Champion)** |
| Regression Architecture | MAE (Days) | RMSE (Days) | $R^2$ Score | MAPE (%) | MSE ($\text{Days}^2$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Accuracy (%)** | 92.69 ± 1.38 | 93.67 ± 1.49 | 94.81 ± 1.87 | 95.11 ± 1.58 | **95.31 ± 1.32** |
| **Macro F1-Score (%)** | 92.74 ± 1.38 | 93.76 ± 1.46 | 94.96 ± 1.79 | 95.21 ± 1.60 | **95.39 ± 1.40** |
| **Weighted F1-Score (%)** | 92.67 ± 1.43 | 93.68 ± 1.51 | 94.83 ± 1.85 | 95.14 ± 1.56 | **95.33 ± 1.30** |
| **Macro Precision (%)** | 93.16 ± 1.27 | 94.10 ± 1.37 | 95.21 ± 1.66 | 95.46 ± 1.50 | **95.54 ± 1.33** |
| **Macro Recall (%)** | 92.64 ± 1.41 | 93.60 ± 1.49 | 94.88 ± 1.77 | 95.19 ± 1.55 | **95.34 ± 1.40** |
| **Log-Loss** | 0.29 ± 0.02 | 0.27 ± 0.03 | 0.21 ± 0.05 | 0.20 ± 0.05 | **0.22 ± 0.03** |
| **Swin-T Baseline** | $1.279 \pm 0.194$ | $2.240 \pm 0.310$ | $0.910 \pm 0.025$ | $15.16 \pm 2.84$ | $5.116 \pm 1.405$ |
| **ResNet-50 FiLM (Standard)** | $0.920 \pm 0.074$ | $1.730 \pm 0.214$ | $0.946 \pm 0.014$ | $13.19 \pm 1.19$ | $3.038 \pm 0.784$ |
| **Dual Ensemble (Previous)** | $0.932 \pm 0.121$ | $1.660 \pm 0.265$ | $0.950 \pm 0.017$ | $12.60 \pm 1.63$ | $2.826 \pm 0.942$ |
| **🏆 Cascaded Stage-Gated ResNet-50** | $\mathbf{0.599 \pm 0.151}$ | $\mathbf{1.292 \pm 0.383}$ | $\mathbf{0.959 \pm 0.024}$ | $\mathbf{8.44 \pm 1.41}$ | $\mathbf{1.818 \pm 1.058}$ |
| **Cascaded ResNet-50 + TTA** | $0.615 \pm 0.197$ | $1.311 \pm 0.422$ | $0.957 \pm 0.027$ | $8.64 \pm 1.94$ | $1.897 \pm 1.217$ |

##### Phase 2: 5-Fold Remaining Shelf Life (RSL) FiLM Regression (Champion Benchmark)
| Metric | ResNet-50 | **ResNet-50 + TTA (Best MAE)** | Swin-T | Swin-T + TTA | **Ensemble + TTA (Best $R^2$)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MAE (Days)** | 0.914 ± 0.131 | **0.862 ± 0.114** (~20.7 h) | 1.247 ± 0.133 | 1.272 ± 0.129 | **0.885 ± 0.096** |
| **RMSE (Days)** | 1.790 ± 0.185 | 1.660 ± 0.205 | 2.223 ± 0.225 | 2.242 ± 0.227 | **1.575 ± 0.219** |
| **$R^2$ Score** | 0.943 ± 0.012 | 0.951 ± 0.012 | 0.912 ± 0.018 | 0.910 ± 0.018 | **0.955 ± 0.012** |
| **MAPE (%)** | 13.77 ± 2.56 | 12.82 ± 2.55 | 14.70 ± 1.83 | 14.94 ± 2.05 | **12.32 ± 2.04** |
| **MSE ($\text{Days}^2$)** | 3.24 ± 0.69 | 2.80 ± 0.68 | 4.99 ± 1.01 | 5.08 ± 1.03 | **2.53 ± 0.69** |
> **Fold 3 Breakthrough Record:** In Fold 3 evaluation, the model achieved an extraordinary **MAE of 0.43 days (~10.3 hours)**.

> **Key Findings from Champion V2:**
> 1. **30% Error Drop:** FiLM modulation slashed RSL regression error from 1.235 days to **0.862 days** (~20.7 hours), outperforming naive concatenation by a massive margin.
> 2. **Cross-Package Reliability:** Classification accuracy reached **95.31%** while inter-fold variance fell to **±1.32%**, proving robustness across unobserved biological packs.
> 3. **Statistical Significance:** Paired t-test confirms Ensemble+TTA significantly outperforms Swin-T baseline ($p = 0.0029$).

---

## 📈 Visual Results
### 3. International Literature Comparison

### Biological Spoilage Classification (Phase 1)
![Training Curves](assets/training_curves.png)
| Study & Packaging Setup | Food Matrix | Methodology | Reported Error Metric |
| :--- | :--- | :--- | :--- |
| **Patel et al. (*Food Packag. Shelf Life*, 2024)** | Sweet Cherry (MAP) | 1D-CNN + Gas Sensors | $\text{RMSE} \approx 3.6 - 4.8\text{ days}$ |
| **Liu et al. (*IEEE Access*, 2025)** | Blueberry in PET | PSO-CNN-BiLSTM-MHA | $\text{MAE} \approx 0.68 - 0.85\text{ days}$ |
| **PAMIF-Net (*MDPI Foods*, 2024)** | White Mushroom | Hyperspectral Imaging | $R^2 \approx 0.94$ (Lab Spectral Equipment) |
| **Proposed Work (This Repository)** | *A. bisporus* (Active Bilayer Pad) | **Cascaded Stage-Gated Vision** | $\mathbf{\text{MAE} = 0.599\text{ d}~(\sim 14.4\text{ h}) \mid R^2 = 0.959}$ |

#### Test Set Confusion Matrices (Classification)
| ResNet50 (86.11% Test) | Swin Transformer (91.67% Test) |
| :---: | :---: |
| ![CM ResNet50](assets/cm_resnet50.png) | ![CM Swin-T](assets/cm_swin_t.png) |
---

#### Explainability: Defect Attention vs. Specular Glare (Grad-CAM)
![Grad-CAM](assets/gradcam_explainability.png)
*Swin Transformer effectively bypasses plastic wrap reflections and focuses exclusively on localized browning patches on the mushroom cap.*
## 🔬 Visual Diagnostics & Model Explainability

### Multimodal Remaining Shelf Life (RSL) Regression (Phase 2)
![RSL Training Curves](assets/rsl_training_curves.png)
### Grad-CAM Attention Across Biological Spoilage Stages:
<div align="center">
  <img src="assets/figure6_gradcam_explainability.png" alt="Grad-CAM Attention Analysis" width="95%" />
</div>

#### Actual vs. Predicted RSL on Unseen Test Samples (IDs: 1, 4, 21)
| Multimodal ResNet50 ($R^2=0.901$) | Multimodal Swin-T ($R^2=0.913$) |
| :---: | :---: |
| ![Actual vs Pred ResNet50](assets/rsl_actual_vs_pred_resnet50.png) | ![Actual vs Pred Swin-T](assets/rsl_actual_vs_pred_swin_t.png) |
*Grad-CAM heatmaps verify that the network ignores plastic zip-lock reflections and locks its receptive field directly onto polyphenol oxidase (PPO) enzymatic browning patches.*

#### Qualitative Multi-Treatment Test Inference
![Test Predictions](assets/rsl_test_samples_predictions.png)
---

### 5-Fold Cross-Validation Statistical Diagnostics
## 📁 Repository Structure

#### Baseline 5-Fold Diagnostics
| Phase 1: 5-Fold Accuracy per Fold | Phase 2: Pooled 5-Fold RSL Error Distributions |
| :---: | :---: |
| ![5-Fold Accuracy](assets/phase1_5fold_accuracy_comparison.png) | ![5-Fold RSL Diagnostics](assets/phase2_5fold_rsl_diagnostics.png) |
```text
Mushroom-SmartPackaging-DL/
├── assets/                                      # 300 DPI Publication-grade figures
│   ├── figure1_clahe_preprocessing_comparison.png  # LAB-CLAHE glare reduction analysis
│   ├── figure2_data_augmentation_grid.png          # Dual-view (Back & Side) augmentations
│   ├── figure3_sample_id_cv5_partition_plan.png    # 5-Fold Zero-Leakage biological matrix
│   ├── figure4_architecture_schematic.png          # Cascaded Stage-Gated pipeline diagram
│   ├── figure5_confusion_matrices.png              # 5-Fold pooled confusion matrices
│   ├── figure6_gradcam_explainability.png          # Grad-CAM biological defect attention
│   ├── figure7_rsl_regression_diagnostics.png      # Actual vs. Predicted & residuals
│   └── figure8_ablation_study.png                  # Ablation study hierarchy
│
├── notebooks/                                   # Ready-to-run Kaggle GPU Notebooks
│   ├── kaggle_mushroom_cascaded_v3.ipynb           # Executable Cascaded V3 Notebook
│   └── kaggle-mushroom-cascaded-v3-results.ipynb   # Executed Benchmark on Tesla T4 GPU
│
├── report_goodini.tex                           # Master XeLaTeX source code (Vazirmatn)
├── report_goodini.pdf                           # Final 7-page technical document
├── splits_cv5.json                              # Deterministic biological split dictionary
├── requirements.txt                             # Python dependencies
├── LICENSE                                      # MIT Open Source License
└── README.md                                    # Comprehensive documentation
```

#### 🏆 Champion V2 (FiLM Conditioning & TTA Ensemble) Diagnostics
| Phase 1: V2 Champion Accuracy per Fold | Phase 2: V2 Champion FiLM RSL Error Diagnostics |
| :---: | :---: |
| ![V2 Accuracy Comparison](assets/phase1_v2_accuracy_comparison.png) | ![V2 RSL Diagnostics](assets/phase2_v2_rsl_diagnostics.png) |

---

## 🚀 Quick Start
## 🚀 Quick Start & Reproduction

### 1. Installation
### 1. Requirements & Installation
```bash
git clone https://github.com/<your-username>/Mushroom-SmartPackaging-DL.git
git clone https://github.com/MohammadHaghighat/Mushroom-SmartPackaging-DL.git
cd Mushroom-SmartPackaging-DL
pip install -r requirements.txt
```

### 2. Run Phase 1 (Quality Classification)
```bash
cd 1_Quality_Classification
python train.py --model swin_t --epochs 35 --batch-size 16
```
### 2. Running on Kaggle GPU (Tesla T4)
1. Upload `notebooks/kaggle_mushroom_cascaded_v3.ipynb` to Kaggle.
2. Mount the dataset or set `DATASET_DIR = Path('preprocessed_224')`.
3. Enable GPU accelerator (`GPU T4 x2` or `P100`).
4. Click **Run All** to execute the complete 5-fold cross-validation pipeline.

### 3. Run Phase 2 (Shelf Life Regression)
```bash
cd 2_Shelf_Life_Regression
python train.py --model swin_t --epochs 35 --batch-size 16
---

## 📜 Citation & Master's Thesis Reference
If this repository or the cascaded machine vision architecture assists your research, please cite:

```bibtex
@mastersthesis{Haghighat2026MushroomPackaging,
  author       = {Mohammad Haghighat},
  title        = {Two-Stage Computer Vision System for Non-Destructive Spoilage Monitoring and Shelf-Life Prediction of Active Packaged White Button Mushrooms},
  school       = {Master of Science Thesis in Food Science and Technology},
  year         = {2026},
  note         = {Supervised by Food Science & Technology Faculty}
}
```

### 4. Interactive Kaggle Notebooks (GPU Accelerated)
* **Classification & Grad-CAM:** Open `1_Quality_Classification/kaggle_mushroom_pipeline.ipynb` on Kaggle.
* **Shelf Life Regression:** Open `2_Shelf_Life_Regression/kaggle_mushroom_rsl_pipeline.ipynb` on Kaggle.

---

## 📄 License & Attribution
This project is open-source under the [MIT License](LICENSE).
Feel free to star ⭐ this repository if it aids your research or application.
*Distributed under the MIT License. Developed for Smart Food Packaging Research.*
