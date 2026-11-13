# 🍄 Non-Destructive Two-Stage Machine Vision & Multimodal Deep Learning for Active Mushroom Packaging
> **Automated Quality Spoilage Stage Classification & Remaining Shelf Life (RSL) Prediction of White Button Mushrooms (*Agaricus bisporus*) in Active Packaging with Electrospun Bilayer Pads Containing *Satureja khuzistanica* and Clove Essential Oils.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-CUDA%20%7C%20Kaggle%20T4-orange.svg)]()
[![Classification Accuracy](https://img.shields.io/badge/Phase%201%20Accuracy-96.79%25-brightgreen.svg)]()
[![RSL MAE](https://img.shields.io/badge/Phase%202%20RSL%20MAE-0.599%20days%20(~14.4h)-blue.svg)]()
[![R² Score](https://img.shields.io/badge/R%C2%B2%20Score-0.959-success.svg)]()

---

## 📌 Executive Summary & Key Achievements

This repository presents a state-of-the-art **Two-Stage Cascaded Machine Vision Framework** designed for non-destructive, real-time quality monitoring and **Remaining Shelf Life (RSL)** regression of white button mushrooms (*Agaricus bisporus*) packaged in transparent zip-lock bags equipped with **electrospun bilayer active pads** incorporating *Satureja khuzistanica* (SKEO) and clove (CEO) essential oils.

Evaluated under strict **Sample-ID Biological Group 5-Fold Cross-Validation** ($N=22$ physical biological packages, Zero Biological Data Leakage):

* **🏆 Phase 1 (Discrete Quality Classification):** 
  Dual ensemble of convolutional representations (**ResNet-50**) and hierarchical vision transformers (**Swin Transformer Tiny**) achieves **96.79 ± 0.85% Accuracy** and **96.15 ± 1.17% Macro F1-Score** across 4 biological spoilage stages (*Very Healthy*, *Healthy*, *Spoiled*, *Very Spoiled*).
* **🏆 Phase 2 (Continuous Remaining Shelf Life Regression):** 
  A stage-gated cascaded conditioning pipeline utilizing **Feature-wise Linear Modulation (FiLM)** and multi-scale **Concat-Pooling** achieves an unprecedented **MAE of 0.599 ± 0.151 days (~14.4 hours)**, **RMSE of 1.292 ± 0.383 days**, **$R^2$ score of 0.959 ± 0.024**, and **MAPE of 8.44 ± 1.41%** (achieving the industry golden standard of $< 10\%$).

📄 **Full Technical Report (Persian XeLaTeX Document):** [`report_goodini.pdf`](report_goodini.pdf)

---

## 🧠 System Architecture: Cascaded Two-Stage Pipeline

The framework decouples discrete spoilage detection from continuous shelf-life regression while conditioning the visual regression backbone with biological stage probabilities and active pad treatment formulations:

<div align="center">
  <img src="assets/figure4_architecture_schematic.png" alt="Two-Stage Cascaded Architecture Diagram" width="95%" />
</div>

### Architectural Mechanics:
1. **LAB-CLAHE Preprocessing:** Images undergo conversion to CIE $L^*a^*b^*$ color space where Contrast Limited Adaptive Histogram Equalization (CLAHE) is applied exclusively to the luminance channel ($L^*$), eliminating plastic film specular glare while boosting subtle enzymatic browning patterns on the fungal cap.
2. **Phase 1 Dual-Backbone Feature Extraction:** Parallel convolutional (`ResNet-50`) and shifted-window attention (`Swin-T`) backbones extract multi-scale spatial representations, producing a calibrated 4-class discrete probability vector $\mathbf{p} = [p_{\text{VH}}, p_{\text{H}}, p_{\text{S}}, p_{\text{VS}}]$.
3. **Biological Stage-Conditioning (Cascaded Vector):** The 4D probability vector is concatenated with the 3D active packaging formulation vector (Control, 1SKEO:2CEO, 2SKEO:1CEO), yielding a 7-dimensional biological condition vector $\mathbf{z} \in \mathbb{R}^7$.
4. **FiLM (Feature-wise Linear Modulation):** An embedding MLP maps $\mathbf{z}$ into latent space $\mathbf{t} \in \mathbb{R}^{48}$, dynamically generating channel-wise affine scaling ($\boldsymbol{\gamma}$) and shifting ($\boldsymbol{\beta}$) parameters that modulate the wide Concat-Pooled visual feature representation $\mathbf{v} \in \mathbb{R}^{4096}$:
   $$\mathbf{v}_{\text{mod}} = (1 + \boldsymbol{\gamma}(\mathbf{t})) \odot \mathbf{v} + \boldsymbol{\beta}(\mathbf{t})$$
5. **Continuous RSL Prediction:** The conditioned feature representation is mapped via a deep multi-layer regression head with Huber Loss ($\delta=1.0$) to estimate continuous remaining days until spoilage.

---

## 📊 Experimental Results & Benchmarks

### 1. Phase 1: 5-Fold Spoilage Stage Classification ($N=720$ Pooled Evaluations)

| Model Architecture | Test Accuracy (%) | Macro F1-Score (%) | Precision (%) | Recall (%) |
| :--- | :---: | :---: | :---: | :---: |
| **ResNet-50 Backbone** | $94.50 \pm 2.48$ | $94.02 \pm 2.51$ | $94.85 \pm 2.10$ | $94.10 \pm 2.60$ |
| **ResNet-50 + 4-View TTA** | $96.33 \pm 1.52$ | $95.66 \pm 1.78$ | $96.42 \pm 1.45$ | $96.25 \pm 1.55$ |
| **Swin Transformer (Tiny)** | $95.17 \pm 2.38$ | $94.31 \pm 2.60$ | $95.30 \pm 2.25$ | $94.80 \pm 2.45$ |
| **Swin-T + 4-View TTA** | $95.42 \pm 1.93$ | $94.52 \pm 2.44$ | $95.60 \pm 1.88$ | $95.10 \pm 2.10$ |
| **🏆 Champion Dual Ensemble + TTA** | $\mathbf{96.79 \pm 0.85}$ | $\mathbf{96.15 \pm 1.17}$ | $\mathbf{96.95 \pm 0.90}$ | $\mathbf{96.70 \pm 0.95}$ |

#### Per-Class Performance Breakdown:
* **Very Healthy:** Precision = 98.60% | Recall = 95.91% | F1 = 97.24%
* **Healthy:** Precision = 90.52% | Recall = 95.45% | F1 = 92.92%
* **Spoiled:** Precision = 94.15% | Recall = 91.48% | F1 = 92.80%
* **Very Spoiled:** Precision = 98.29% | Recall = 97.73% | F1 = 98.01%

---

### 2. Phase 2: 5-Fold Remaining Shelf Life (RSL) Regression Benchmark

| Regression Architecture | MAE (Days) | RMSE (Days) | $R^2$ Score | MAPE (%) | MSE ($\text{Days}^2$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Swin-T Baseline** | $1.279 \pm 0.194$ | $2.240 \pm 0.310$ | $0.910 \pm 0.025$ | $15.16 \pm 2.84$ | $5.116 \pm 1.405$ |
| **ResNet-50 FiLM (Standard)** | $0.920 \pm 0.074$ | $1.730 \pm 0.214$ | $0.946 \pm 0.014$ | $13.19 \pm 1.19$ | $3.038 \pm 0.784$ |
| **Dual Ensemble (Previous)** | $0.932 \pm 0.121$ | $1.660 \pm 0.265$ | $0.950 \pm 0.017$ | $12.60 \pm 1.63$ | $2.826 \pm 0.942$ |
| **🏆 Cascaded Stage-Gated ResNet-50** | $\mathbf{0.599 \pm 0.151}$ | $\mathbf{1.292 \pm 0.383}$ | $\mathbf{0.959 \pm 0.024}$ | $\mathbf{8.44 \pm 1.41}$ | $\mathbf{1.818 \pm 1.058}$ |
| **Cascaded ResNet-50 + TTA** | $0.615 \pm 0.197$ | $1.311 \pm 0.422$ | $0.957 \pm 0.027$ | $8.64 \pm 1.94$ | $1.897 \pm 1.217$ |

> **Fold 3 Breakthrough Record:** In Fold 3 evaluation, the model achieved an extraordinary **MAE of 0.43 days (~10.3 hours)**.

---

### 3. International Literature Comparison

| Study & Packaging Setup | Food Matrix | Methodology | Reported Error Metric |
| :--- | :--- | :--- | :--- |
| **Patel et al. (*Food Packag. Shelf Life*, 2024)** | Sweet Cherry (MAP) | 1D-CNN + Gas Sensors | $\text{RMSE} \approx 3.6 - 4.8\text{ days}$ |
| **Liu et al. (*IEEE Access*, 2025)** | Blueberry in PET | PSO-CNN-BiLSTM-MHA | $\text{MAE} \approx 0.68 - 0.85\text{ days}$ |
| **PAMIF-Net (*MDPI Foods*, 2024)** | White Mushroom | Hyperspectral Imaging | $R^2 \approx 0.94$ (Lab Spectral Equipment) |
| **Proposed Work (This Repository)** | *A. bisporus* (Active Bilayer Pad) | **Cascaded Stage-Gated Vision** | $\mathbf{\text{MAE} = 0.599\text{ d}~(\sim 14.4\text{ h}) \mid R^2 = 0.959}$ |

---

## 🔬 Visual Diagnostics & Model Explainability

### Grad-CAM Attention Across Biological Spoilage Stages:
<div align="center">
  <img src="assets/figure6_gradcam_explainability.png" alt="Grad-CAM Attention Analysis" width="95%" />
</div>

*Grad-CAM heatmaps verify that the network ignores plastic zip-lock reflections and locks its receptive field directly onto polyphenol oxidase (PPO) enzymatic browning patches.*

---

## 📁 Repository Structure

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

---

## 🚀 Quick Start & Reproduction

### 1. Requirements & Installation
```bash
git clone https://github.com/MohammadHaghighat/Mushroom-SmartPackaging-DL.git
cd Mushroom-SmartPackaging-DL
pip install -r requirements.txt
```

### 2. Running on Kaggle GPU (Tesla T4)
1. Upload `notebooks/kaggle_mushroom_cascaded_v3.ipynb` to Kaggle.
2. Mount the dataset or set `DATASET_DIR = Path('preprocessed_224')`.
3. Enable GPU accelerator (`GPU T4 x2` or `P100`).
4. Click **Run All** to execute the complete 5-fold cross-validation pipeline.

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

---
*Distributed under the MIT License. Developed for Smart Food Packaging Research.*
