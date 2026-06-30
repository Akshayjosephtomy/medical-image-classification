# Medical Image Classification

> **Author:** Akshay Joseph Tomy &nbsp;|&nbsp; Academic Minor Project  
> ⚠️ *Not intended for real medical diagnosis*

---

## Overview

An end-to-end deep learning pipeline for medical image classification that integrates:

| Component | Technology |
|---|---|
| Classification model | ResNet50 (transfer learning from ImageNet) |
| Federated learning | FedAvg & FedProx across 5 simulated hospital clients |
| Differential privacy | DP-SGD — gradient clipping + Gaussian noise |
| Explainable AI | Grad-CAM · Grad-CAM++ · LIME |
| Web interface | Flask + Bootstrap 5 dashboard |
| Datasets | NIH Chest X-ray (Pneumonia) · Brain MRI (Tumor) |

---

## Project Structure

```
Medical Image Classification/
├── config/
│   └── config.yaml              ← all hyper-parameters & paths
├── data/
│   ├── dataset.py               ← MedicalImageDataset, DataLoaders
│   ├── preprocessing.py         ← resize, normalise, split
│   └── federated_split.py       ← IID / Non-IID hospital partitions
├── models/
│   ├── cnn_model.py             ← 4-block custom CNN
│   └── resnet_model.py          ← ResNet50 classifier head
├── training/
│   ├── trainer.py               ← centralised training loop
│   ├── federated_trainer.py     ← FederatedClient / FederatedServer
│   └── privacy.py               ← DP-SGD engine + privacy accountant
├── evaluation/
│   └── metrics.py               ← accuracy, F1, ROC-AUC, CM plots
├── xai/
│   ├── gradcam.py               ← Grad-CAM & Grad-CAM++
│   └── lime_explainer.py        ← LIME superpixel explainer
├── flask_app/
│   ├── app.py                   ← Flask routes + REST API
│   ├── templates/               ← base / index / result / dashboard
│   └── static/css+js            ← Bootstrap 5 UI
├── scripts/
│   ├── download_data.py         ← Kaggle download & organisation
│   ├── train.py                 ← training entry-point (std / federated)
│   └── evaluate.py              ← evaluation + XAI generation
├── requirements.txt
└── .gitignore
```

---

## Quick Start

### 1 · Install dependencies

```bash
pip install -r requirements.txt
```

### 2 · Get data

**Option A — Kaggle (real dataset)**
```bash
# Place kaggle.json in ~/.kaggle/  then:
python scripts/download_data.py --dataset chest_xray
# or:
python scripts/download_data.py --dataset brain_mri
```

**Option B — Synthetic (no Kaggle needed, for testing)**
```bash
python scripts/download_data.py --dataset chest_xray --sample-only
```

### 3 · Train

```bash
# Centralised
python scripts/train.py --mode standard

# Federated (FedAvg / FedProx across 5 simulated hospitals)
python scripts/train.py --mode federated
```

### 4 · Evaluate

```bash
python scripts/evaluate.py --model-path models/saved/best_model.pth
```
Outputs `results/metrics.json`, confusion matrix, ROC curve, and Grad-CAM / LIME images.

### 5 · Launch web app

```bash
python flask_app/app.py --model-path models/saved/best_model.pth
# Open http://127.0.0.1:5000
```

---

## Configuration

All settings live in `config/config.yaml`:

```yaml
dataset:
  name: "chest_xray"     # or "brain_mri"

training:
  epochs: 50
  learning_rate: 0.001
  batch_size: 32

federated:
  num_clients: 5
  num_rounds: 20
  strategy: "fedavg"     # or "fedprox"

privacy:
  use_differential_privacy: true
  epsilon: 1.0
  delta: 1.0e-5

model:
  architecture: "resnet50"   # or "custom_cnn"
  pretrained: true
```

---

## Architecture

### Model
```
Input 224×224×3
     ↓
ResNet50 backbone (ImageNet pretrained)
     ↓ 2048-d features
Dropout → Linear(2048→256) → ReLU → Dropout → Linear(256→2)
     ↓
Softmax probabilities
```

### Federated Learning (FedAvg)
```
Round 1 … N
  Server broadcasts global weights
      ↓
  Hospital 1–5: local SGD for 3 epochs
      ↓
  Server aggregates (weighted average by dataset size)
      ↓
  Evaluate global model on test set
```

### Differential Privacy (DP-SGD)
For each training batch:
1. Compute per-sample gradients
2. Clip L2 norm to `max_grad_norm = 1.0`
3. Add Gaussian noise ~ N(0, σ²I), σ = noise_multiplier × clip_norm
4. Apply optimizer step

Privacy budget: **(ε = 1.0, δ = 1×10⁻⁵)**

---

## Explainability

| Method | What it shows |
|---|---|
| **Grad-CAM** | Class-discriminative regions via gradient-weighted activation maps |
| **Grad-CAM++** | More precise localisation using higher-order gradients |
| **LIME** | Model-agnostic superpixel importance using local linear approximation |

---

## Ethical Considerations

- Datasets are publicly available and ethically sourced from Kaggle
- Project is developed for **academic research only**
- No real patient data is stored, transmitted, or identifiable
- Privacy-preserving techniques (federated learning + DP) are implemented
- Model outputs must never be used for clinical decisions

---

## Disclaimer

> This project was developed as an academic minor project. The AI model's
> predictions are **not** a substitute for professional medical diagnosis.
> Always consult a qualified healthcare provider for medical advice.
