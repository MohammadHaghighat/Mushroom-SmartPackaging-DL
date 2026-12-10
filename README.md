# 🍄 Non-Destructive Two-Stage Machine Vision for Active Mushroom Packaging
> **Automated Quality Spoilage Stage Classification & Remaining Shelf Life (RSL) Prediction of White Button Mushrooms (*Agaricus bisporus*) in Transparent Zip-Lock Packaging with Electrospun Bilayer Active Pads Containing *Satureja khuzistanica* and Clove Essential Oils.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-CUDA%20%7C%20Kaggle%20T4-orange.svg)]()
[![Classification Accuracy](https://img.shields.io/badge/Phase%201%20Accuracy-96.79%25-brightgreen.svg)]()
[![RSL MAE](https://img.shields.io/badge/Phase%202%20RSL%20MAE-0.599%20days%20(~14.4h)-blue.svg)]()
[![R² Score](https://img.shields.io/badge/R%C2%B2%20Score-0.959-success.svg)]()

---

## 📌 Executive Summary & Key Achievements

This repository presents a **Two-Stage Cascaded Machine Vision Framework** designed for non-destructive quality monitoring and **Remaining Shelf Life (RSL)** estimation of white button mushrooms (*Agaricus bisporus*) packaged in transparent zip-lock bags equipped with **electrospun bilayer active pads** incorporating *Satureja khuzistanica* (SKEO) and clove (CEO) essential oils.

Evaluated under strict **Sample-ID Biological Group 5-Fold Cross-Validation** ($N=22$ physical biological packages, Zero Biological Data Leakage):

* **🏆 Phase 1 (Discrete Quality Classification):**
  Dual ensemble of convolutional representations (**ResNet-50**) and hierarchical vision transformers (**Swin Transformer Tiny**) achieves **96.79 ± 0.85% Accuracy** and **96.15 ± 1.17% Macro F1-Score** across 4 biological spoilage stages (*Very Healthy*, *Healthy*, *Spoiled*, *Very Spoiled*).
* **🏆 Phase 2 (Continuous Remaining Shelf Life Regression):**
  A stage-gated cascaded conditioning pipeline utilizing **Feature-wise Linear Modulation (FiLM)** and multi-scale **Concat-Pooling** achieves **MAE of 0.599 ± 0.151 days (~14.4 hours)**, **RMSE of 1.292 ± 0.383 days**, **$R^2$ score of 0.959 ± 0.024**, and **MAPE of 8.44 ± 1.41%** (below the 10% food-industry accuracy threshold).

---

## 🧠 System Architecture: Cascaded Two-Stage Pipeline

The framework decouples discrete spoilage detection from continuous shelf-life regression while conditioning the visual regression backbone with biological stage probabilities and active pad treatment formulations:

<div align="center">
  <img src="assets/figure4_architecture_schematic.png" alt="Two-Stage Cascaded Architecture Diagram" width="95%" />
</div>

### Core Pipeline Stages:
1. **LAB-CLAHE Preprocessing (`src/preprocessing.py`):** Images undergo conversion to CIE $L^*a^*b^*$ color space where CLAHE (`clipLimit=2.0`, `tileGridSize=(8,8)`) is applied strictly to the luminance channel ($L^*$), suppressing transparent zip-lock glare while accentuating subtle polyphenol oxidase (PPO) enzymatic browning patterns.
2. **Phase 1 Dual-Backbone Ensemble (`src/models.py`):** Parallel `ResNet-50` and `Swin-T` backbones with 4-view dihedral TTA produce calibrated 4-class spoilage stage probabilities $\mathbf{p} = [p_{\text{VH}}, p_{\text{H}}, p_{\text{S}}, p_{\text{VS}}]$.
3. **Biological Stage-Conditioning:** The 4D probability vector is concatenated with the 3D active packaging treatment vector (`Control`, `1SKEO.2CEO`, `2SKEO.1CEO`), forming a 7D biological condition vector $\mathbf{z} \in \mathbb{R}^7$.
4. **FiLM Modulation & Concat-Pooling (`CascadedResNetRSL`):** An MLP embeds $\mathbf{z}$ into $\mathbf{t} \in \mathbb{R}^{48}$, producing affine scaling ($\boldsymbol{\gamma}$) and shifting ($\boldsymbol{\beta}$) factors that modulate global average + max pooled `ResNet-50` features ($\mathbf{v} \in \mathbb{R}^{2048}$):
   $$\mathbf{v}_{\text{mod}} = (1 + \boldsymbol{\gamma}(\mathbf{t})) \odot \mathbf{v} + \boldsymbol{\beta}(\mathbf{t})$$
5. **Continuous RSL Prediction:** Trained with two-stage warmup + fine-tuning under Huber Loss ($\delta = 0.5$) and an auxiliary classification head, followed by stage-aware zero-floor clamping.

---

## 📊 Experimental Results & Benchmarks

### 1. Phase 1: 5-Fold Spoilage Stage Classification

| Model Architecture | Test Accuracy (%) | Macro F1-Score (%) | Precision (%) | Recall (%) |
| :--- | :---: | :---: | :---: | :---: |
| **ResNet-50 Backbone** | $94.50 \pm 2.48$ | $94.02 \pm 2.51$ | $94.85 \pm 2.10$ | $94.10 \pm 2.60$ |
| **ResNet-50 + 4-View TTA** | $96.33 \pm 1.52$ | $95.66 \pm 1.78$ | $96.42 \pm 1.45$ | $96.25 \pm 1.55$ |
| **Swin Transformer (Tiny)** | $95.17 \pm 2.38$ | $94.31 \pm 2.60$ | $95.30 \pm 2.25$ | $94.80 \pm 2.45$ |
| **Swin-T + 4-View TTA** | $95.42 \pm 1.93$ | $94.52 \pm 2.44$ | $95.60 \pm 1.88$ | $95.10 \pm 2.10$ |
| **🏆 Champion Dual Ensemble + TTA** | $\mathbf{96.79 \pm 0.85}$ | $\mathbf{96.15 \pm 1.17}$ | $\mathbf{96.95 \pm 0.90}$ | $\mathbf{96.70 \pm 0.95}$ |

### 2. Phase 2: 5-Fold Remaining Shelf Life (RSL) Regression

| Regression Architecture | MAE (Days) | RMSE (Days) | $R^2$ Score | MAPE (%) | MSE ($\text{Days}^2$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Swin-T Baseline** | $1.279 \pm 0.194$ | $2.240 \pm 0.310$ | $0.910 \pm 0.025$ | $15.16 \pm 2.84$ | $5.116 \pm 1.405$ |
| **ResNet-50 FiLM (Standard)** | $0.920 \pm 0.074$ | $1.730 \pm 0.214$ | $0.946 \pm 0.014$ | $13.19 \pm 1.19$ | $3.038 \pm 0.784$ |
| **Dual Ensemble (Previous)** | $0.932 \pm 0.121$ | $1.660 \pm 0.265$ | $0.950 \pm 0.017$ | $12.60 \pm 1.63$ | $2.826 \pm 0.942$ |
| **🏆 Cascaded Stage-Gated ResNet-50** | $\mathbf{0.599 \pm 0.151}$ | $\mathbf{1.292 \pm 0.383}$ | $\mathbf{0.959 \pm 0.024}$ | $\mathbf{8.44 \pm 1.41}$ | $\mathbf{1.818 \pm 1.058}$ |
| **Cascaded ResNet-50 + TTA** | $0.615 \pm 0.197$ | $1.311 \pm 0.422$ | $0.957 \pm 0.027$ | $8.64 \pm 1.94$ | $1.897 \pm 1.217$ |

> **Fold 3 Record:** In Fold 3 evaluation, the cascaded model reached **MAE = 0.43 days (~10.3 hours)**.

---

## 🔬 Visual Explainability (Grad-CAM)

<div align="center">
  <img src="assets/figure6_gradcam_explainability.png" alt="Grad-CAM Attention Analysis" width="95%" />
</div>

*Grad-CAM activation maps verify that the network ignores zip-lock plastic glare and localizes onto PPO enzymatic browning regions on the mushroom cap.*

---

## 📁 Repository Structure & Detailed File Guide

```text
Mushroom-SmartPackaging-DL/
├── src/                                           # Modular PyTorch implementation (Cascaded V3)
│   ├── __init__.py
│   ├── preprocessing.py                           # CIE LAB-CLAHE glare suppression
│   ├── dataset.py                                 # Sample-ID 5-fold dataset & augmentations
│   ├── models.py                                  # ResNet-50, Swin-T & CascadedResNetRSL (FiLM)
│   ├── gradcam.py                                 # Grad-CAM explainability hooks & overlays
│   └── train.py                                   # CLI 5-fold & ensemble training runner
│
├── notebooks/                                     # End-to-end Kaggle GPU notebooks (V3)
│   ├── kaggle_mushroom_cascaded_v3.ipynb          # Clean executable Kaggle notebook
│   └── kaggle-mushroom-cascaded-v3-results.ipynb  # Executed notebook with Tesla T4 outputs
│
├── assets/                                        # 8 Final 300-DPI publication figures
│   ├── figure1_clahe_preprocessing_comparison.png
│   ├── figure2_data_augmentation_grid.png
│   ├── figure3_sample_id_cv5_partition_plan.png
│   ├── figure4_architecture_schematic.png
│   ├── figure5_confusion_matrices.png
│   ├── figure6_gradcam_explainability.png
│   ├── figure7_rsl_regression_diagnostics.png
│   └── figure8_ablation_study.png
│
├── splits_cv5.json                                # Sample-ID 5-fold CV split definition (V3)
├── requirements.txt                               # Python package dependencies
├── LICENSE                                        # MIT License
└── README.md                                      # Project documentation
```

### 1. Python Modules (`src/`)
| File | Responsibility & Key Components |
| :--- | :--- |
| [`src/preprocessing.py`](src/preprocessing.py) | Converts raw RGB images to CIE $L^*a^*b^*$ (`apply_lab_clahe`), enhances only the $L^*$ channel via CLAHE (`clipLimit=2.0`, `tileGridSize=(8,8)`), and provides batch directory mirroring (`preprocess_directory`). |
| [`src/dataset.py`](src/dataset.py) | Defines biological `CV_SPLITS` (matching `splits_cv5.json`), `LABEL_MAPPING`, `SPOILAGE_THRESHOLDS`, `calculate_rsl`, task-specific transforms (`get_transforms`), and `MushroomCVDataset` with zero package leakage. |
| [`src/models.py`](src/models.py) | Implements Phase 1 classifiers (`build_resnet50_cls`, `build_swin_t_cls`), Phase 2 `FiLMBlock` and `CascadedResNetRSL` (multi-scale Concat-Pooling, 7D biological conditioning, auxiliary classification head, zero-floor clamping), and 4-view dihedral TTA helpers (`predict_cls_tta`, `predict_cascaded_rsl_tta`). |
| [`src/gradcam.py`](src/gradcam.py) | Provides native PyTorch forward/backward hook `GradCAM` class and `overlay_heatmap` JET blending for visualizing cap browning focus. |
| [`src/train.py`](src/train.py) | Unified CLI entrypoint supporting single-fold (`--fold 0..4`) or full 5-fold cross-validation (`--fold all`) across Phase 1 (including Ensemble+TTA) and Phase 2 Cascaded RSL regression. |

### 2. Kaggle Notebooks (`notebooks/`)
Both notebooks contain the exact same 20-cell V3 experimental pipeline (preprocessing checks, augmentation showcase, 5-fold CV training, Grad-CAM generation, regression diagnostics, ablation study, and statistical paired t-tests):

| Notebook | Purpose |
| :--- | :--- |
| [`notebooks/kaggle_mushroom_cascaded_v3.ipynb`](notebooks/kaggle_mushroom_cascaded_v3.ipynb) | **Clean Executable Template:** Ready to upload to Kaggle GPU (`T4` / `P100`) and click **Run All** to reproduce all models, metrics, and figures from scratch. |
| [`notebooks/kaggle-mushroom-cascaded-v3-results.ipynb`](notebooks/kaggle-mushroom-cascaded-v3-results.ipynb) | **Executed Benchmark Archive:** Saved directly after full execution on Kaggle Tesla T4 GPU (`PyTorch 2.11.0+cu130`), preserving all per-fold console outputs, classification reports, statistical summaries, and embedded charts. |

### 3. Publication Figures (`assets/`) & Root Configs
| File | Description |
| :--- | :--- |
| `figure1_clahe_preprocessing_comparison.png` | Raw vs. `LAB-CLAHE` enhanced image and luminance ($L^*$) histogram expansion. |
| `figure2_data_augmentation_grid.png` | Stochastic training augmentation showcase across dual views (`Back View` & `Side View`). |
| `figure3_sample_id_cv5_partition_plan.png` | Matrix of all 22 physical packages partitioned across 5 folds (`Train` / `Val` / `Test`). |
| `figure4_architecture_schematic.png` | End-to-end schematic of the Two-Stage Cascaded Machine Vision pipeline. |
| `figure5_confusion_matrices.png` | Pooled 5-fold confusion matrices comparing `ResNet-50 + TTA`, `Swin-T + TTA`, and `Champion Ensemble + TTA`. |
| `figure6_gradcam_explainability.png` | `Grad-CAM` activation maps across all 4 spoilage grades (`Very Healthy` to `Very Spoiled`). |
| `figure7_rsl_regression_diagnostics.png` | Predicted vs. actual RSL scatter plot ($R^2 = 0.959$) and Gaussian residual error distribution. |
| `figure8_ablation_study.png` | Step-by-step ablation chart quantifying MAE and $R^2$ improvements up to Cascaded V3. |
| [`splits_cv5.json`](splits_cv5.json) | Deterministic Sample-ID 5-fold split JSON synchronized with `src/dataset.py` and the V3 notebooks. |
| [`requirements.txt`](requirements.txt) | Unified dependencies (`torch`, `torchvision`, `opencv-python`, `scikit-learn`, `scipy`, `matplotlib`, `pillow`, `tqdm`). |

---

## 🚀 Quick Start

### 1. Installation
```bash
git clone https://github.com/MohammadHaghighat/Mushroom-SmartPackaging-DL.git
cd Mushroom-SmartPackaging-DL
pip install -r requirements.txt
```

### 2. Run Modular CLI Training (`src/`)
Run the full 5-fold pipeline (Phase 1 Ensemble + Phase 2 Cascaded RSL):
```bash
python -m src.train --data-dir preprocessed_224 --ckpt-dir checkpoints_cv5 --splits splits_cv5.json --fold all --phase both
```
Or run a single fold (e.g., Fold 0):
```bash
python -m src.train --data-dir preprocessed_224 --ckpt-dir checkpoints_cv5 --fold 0 --phase both
```

### 3. Run Full 5-Fold Benchmark on Kaggle GPU
1. Upload [`notebooks/kaggle_mushroom_cascaded_v3.ipynb`](notebooks/kaggle_mushroom_cascaded_v3.ipynb) to Kaggle and attach the preprocessed dataset.
2. Enable GPU acceleration (`Tesla T4` or `P100`) and run all cells.

---

## 📜 Citation & License

```bibtex
@misc{Haghighat2026MushroomPackaging,
  author       = {Mohammad Haghighat},
  title        = {Two-Stage Computer Vision System for Non-Destructive Spoilage Monitoring and Shelf-Life Prediction of Active Packaged White Button Mushrooms},
  year         = {2026},
  howpublished = {\url{https://github.com/MohammadHaghighat/Mushroom-SmartPackaging-DL}}
}
```

Released under the [MIT License](LICENSE).
