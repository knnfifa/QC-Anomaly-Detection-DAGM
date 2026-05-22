# 🔬 AI Visual QC Inspector

> **Production-grade unsupervised defect detection system** for industrial surface inspection using PatchCore deep learning with real-time anomaly localization, multi-class support, and comprehensive reporting.

[![Python](https://img.shields.io/badge/Python-3.12-blue?style=flat-square)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.x-red?style=flat-square)](https://streamlit.io)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-orange?style=flat-square)](https://pytorch.org)
[![PatchCore](https://img.shields.io/badge/Model-PatchCore-purple?style=flat-square)]()
[![Class9 F1](https://img.shields.io/badge/Class9_F1-100%25-brightgreen?style=flat-square)]()
[![Class4 F1](https://img.shields.io/badge/Class4_F1-99.26%25-green?style=flat-square)]()
[![Class7 F1](https://img.shields.io/badge/Class7_F1-97.30%25-green?style=flat-square)]()

---

## 📌 Overview

This project implements an end-to-end **visual quality control (QC) inspection pipeline** that detects surface defects without requiring labeled training data. The system uses PatchCore — the current state-of-the-art for unsupervised anomaly detection — with patch-level feature extraction for precise defect localization.

### Key Results on DAGM 2007 Dataset

| Material Class | AUROC | F1 Score | Precision | Recall | Threshold |
|---|---|---|---|---|---|
| Class 9 — Textile/Fabric | **1.000** | **100.00%** | 100% | 100% | 0.4048 |
| Class 4 — Metal Grid | **1.000** | **99.26%** | 98.55% | 100% | 0.5192 |
| Class 7 — Carbon Fiber | **1.000** | **97.30%** | 96.67% | 98% | 0.5906 |

---

## ✨ Features

| Feature | Description |
|---|---|
| 🎯 **Multi-class Detection** | Switch between 3 material classes via dropdown |
| 🌡️ **Anomaly Heatmap** | Jet colormap overlay showing defect severity |
| ⚠️ **Confidence Scoring** | PASS / UNCERTAIN / DEFECT with confidence level |
| 🔍 **Side-by-side Comparison** | Original vs heatmap view for defect analysis |
| 📈 **History Tracking** | Session log with defect rate trend graph |
| 📄 **PDF Report Export** | Professional QC report with images and statistics |
| 📊 **Score Distribution** | Histogram of anomaly scores per batch |
| ✅ **Input Validation** | File size, dimension, format, and corruption checks |
| ⏱️ **Inference Timing** | Per-image inference time display |
| 🗑️ **Batch Reset** | Clear and upload new batch without page refresh |

---

## 🏗️ Architecture

```
Input Image
    │
    ▼
ResNet18 (pretrained, frozen)     ← ImageNet feature extractor
    │  patch-level features
    ▼
PatchCore Memory Bank             ← Coreset-sampled normal patches
    │  nearest-neighbor distance
    ▼
Anomaly Score + Heatmap           ← Image-level + pixel-level detection
    │
    ▼
Threshold Decision                ← PASS / UNCERTAIN / DEFECT
    │
    ▼
Streamlit UI                      ← Visualization + Export + History
```

---

## 🗂️ Project Structure

```
Project_Image-main/
├── qc/
│   ├── anomaly.py          # Feature extraction + KNN anomaly scoring
│   ├── dip.py              # Digital Image Processing segmentation
│   ├── report.py           # Overlay drawing + CSV writing
│   ├── typology.py         # Defect type classification
│   └── data_utils.py       # Image loading utilities
├── tools/
│   ├── bootstrap_build_from_unlabeled.py
│   └── filter_normal_by_label.py
├── ui/
│   ├── app.py              # Streamlit web interface
│   └── pdf_report.py       # PDF report generator
├── patchcore_output/       # Class 9 model
├── patchcore_class4/       # Class 4 model
├── patchcore_class7/       # Class 7 model
├── qc.cfg.yaml
├── qc.cfg.class9.yaml
└── requirements.txt
```

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/knnfifa/QC-Anomaly-Detection-DAGM.git
cd QC-Anomaly-Detection-DAGM/Project_Image-main
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
pip install anomalib
pip install "numpy<2"
```

### 3. Download DAGM 2007 Dataset

```python
import kagglehub
path = kagglehub.dataset_download(
    'mhskjelvareid/dagm-2007-competition-dataset-optical-inspection'
)
print('Downloaded to:', path)
```

### 4. Train models (or use pretrained)

```bash
# Train Class 9
python -c "
import torch, sys, cv2, numpy as np
from pathlib import Path
sys.path.insert(0, '.')
from qc.anomaly import _build_backbone, extract_feature, AnomalyKNN
# ... see train scripts
"
```

### 5. Run the app

```bash
streamlit run ui/app.py
```

---

## 🔬 Method Details

### PatchCore (CVPR 2022)

PatchCore maintains a **memory bank of patch-level features** extracted from normal images. At inference, the anomaly score is the maximum distance from any patch feature to its nearest neighbor in the memory bank — this enables precise pixel-level localization unlike image-level methods.

Key advantages over simpler KNN approaches:
- Patch-level features capture local texture anomalies
- Coreset sampling reduces memory bank size while preserving coverage
- Produces anomaly heatmaps for defect localization

### Confidence & Uncertainty Zone

Rather than a hard threshold, the system uses a ±5% uncertainty margin:
- `score > threshold + 0.05` → **DEFECT** (High Confidence)
- `threshold - 0.05 < score < threshold + 0.05` → **UNCERTAIN** (Low Confidence)  
- `score < threshold - 0.05` → **PASS** (High Confidence)

### Optimal Threshold Selection

Thresholds are selected to maximize F1 score on the validation set, balancing precision and recall for each material class independently.

---

## 📊 Dataset

**DAGM 2007** — A benchmark dataset for surface defect detection in industrial textures.

| Split | Class 9 | Class 4 | Class 7 |
|---|---|---|---|
| Normal (train) | 1,000 | 507 | 1,000 |
| Normal (test) | 1,000 | 507 | 1,000 |
| Defect (test) | 150 | 68 | 150 |

Download: [Kaggle — DAGM 2007](https://www.kaggle.com/datasets/mhskjelvareid/dagm-2007-competition-dataset-optical-inspection)

---

## 📄 License

MIT License

---

## 🙏 References

- Roth et al. "Towards Total Recall in Industrial Anomaly Detection" (CVPR 2022) — PatchCore
- DAGM 2007 Competition Dataset
