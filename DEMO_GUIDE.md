# Medical Image Classification - Complete Demo Guide

## 1. Prerequisites

- Windows PowerShell
- Python 3.14+ (accessed via `py` command)
- **Open terminal in project directory**: `C:\minor project\Medical Image Classification`
- All commands below assume you are already in the project directory

---

## 2. One-Time Setup

### 2.1 Install dependencies

```powershell
py -m pip install -r requirements.txt
```

### 2.2 Optional quick bootstrap (already available)

```powershell
.\run_app.bat
```

This batch script installs key dependencies, creates sample data, and starts the Flask app.

---

## 3. Data Preparation

### 3.1 Fast demo dataset (recommended)

```powershell
py scripts\download_data.py --dataset chest_xray --sample-only
```

### 3.2 Real dataset (optional)

```powershell
py scripts\download_data.py --dataset chest_xray
```

Or for Brain MRI:

```powershell
py scripts\download_data.py --dataset brain_mri
```

---

## 4. Training Commands

## 4.1 Standard (centralized) training

```powershell
py scripts\train.py --mode standard --config config\config.yaml
```

### 4.2 Federated training (FedAvg/FedProx)

```powershell
py scripts\train.py --mode federated --config config\config.yaml
```

Expected saved models:

- `models/saved/best_model.pth` (standard)
- `models/saved/federated_model.pth` (federated)

---

## 5. Evaluation and XAI

### 5.1 Run evaluation with checkpoint

```powershell
py scripts\evaluate.py --model-path models\saved\best_model.pth --config config\config.yaml
```

### 5.2 Expected output artifacts

- `results/metrics.json`
- `results/confusion_matrix.png`
- `results/roc_curve.png`
- `results/xai/gradcam_*.png`
- `results/xai/gradcampp_*.png`
- `results/xai/lime_*.png`

---

## 6. Run Flask Application

### 6.1 Start app

```powershell
py flask_app\app.py --model-path models\saved\best_model.pth --dataset-type chest_xray --host 127.0.0.1 --port 5000
```

### 6.2 Open in browser

- `http://127.0.0.1:5000`

### 6.3 Stop app

- In the running terminal: `Ctrl + C`

---

## 7. Positive Demo Scenarios (Happy Path)

### Scenario P1: Web upload and prediction

1. Open home page.
2. Upload valid image (`.jpg`, `.jpeg`, or `.png`).
3. Click `Analyse`.
4. Verify on result page:
   - predicted class
   - confidence
   - class probabilities
   - Grad-CAM overlay image

### Scenario P2: Dashboard metrics and charts

1. Open `Dashboard`.
2. Verify:
   - Accuracy/F1/Precision/ROC-AUC cards
   - confusion matrix image
   - ROC curve image

### Scenario P3: API prediction success

```powershell
curl.exe -s -X POST -F "file=@data/processed/test/NORMAL/sample_0000.jpg" http://127.0.0.1:5000/api/predict
```

Expected JSON keys:

- `prediction`
- `confidence`
- `probabilities`
- `model_trained`
- `model_source`

### Scenario P4: Prediction history update

1. Execute one web prediction and one API prediction.
2. Open dashboard.
3. Verify recent predictions table includes new entries.

---

## 8. Negative Demo Scenarios (Error Handling)

### Scenario N1: API call without file

```powershell
curl.exe -s -X POST http://127.0.0.1:5000/api/predict
```

Expected: JSON error (no file provided), HTTP 400.

### Scenario N2: Unsupported file type

Web:

1. Upload `.txt` file from UI.
2. Expected flash message: unsupported file type.

API:

```powershell
"dummy text" | Out-File -Encoding ascii temp.txt
curl.exe -s -X POST -F "file=@temp.txt" http://127.0.0.1:5000/api/predict
```

Expected: JSON error (`Invalid file type`), HTTP 400.

Cleanup:

```powershell
Remove-Item .\temp.txt -ErrorAction SilentlyContinue
```

### Scenario N3: Empty file upload

```powershell
New-Item -Path .\empty.jpg -ItemType File -Force | Out-Null
curl.exe -s -X POST -F "file=@empty.jpg" http://127.0.0.1:5000/api/predict
```

Expected: API error response (processing failure path).

Cleanup:

```powershell
Remove-Item .\empty.jpg -ErrorAction SilentlyContinue
```

### Scenario N4: Oversized file (>16 MB)

1. Upload an image larger than 16 MB in web UI.
2. Expected: flash error `File exceeds 16 MB limit.`

### Scenario N5: Start app with missing model checkpoint

```powershell
py flask_app\app.py --model-path models\saved\not_found.pth --dataset-type chest_xray
```

Expected:

- app still starts
- warning in logs about untrained weights
- API response includes warning message and `model_trained` false

### Scenario N6: Unknown route

```powershell
curl.exe -i http://127.0.0.1:5000/not-a-route
```

Expected: HTTP 404.

---

## 9. Complete Demo Flow (Presentation Order)

1. Install dependencies (or mention already installed).
2. Generate sample data (`--sample-only`).
3. Train model (standard or federated).
4. Evaluate model and generate XAI outputs.
5. Start Flask app.
6. Show web upload prediction result.
7. Show dashboard metrics + charts + history.
8. Run API prediction command live.
9. Run one negative scenario (e.g., no-file API or invalid extension).
10. Explain security and interpretability components:
    - differential privacy in training
    - Grad-CAM/LIME explainability outputs

---

## 10. Quick Troubleshooting

### Python command not found

Use the `py` command:

```powershell
py --version
```

### Port already in use

Start Flask on another port:

```powershell
py flask_app\app.py --model-path models\saved\best_model.pth --dataset-type chest_xray --port 5001
```

Open `http://127.0.0.1:5001`.

### Missing metrics on dashboard

Run evaluation first:

```powershell
py scripts\evaluate.py --model-path models\saved\best_model.pth
```

### Slow demo due to LIME

For fast stage demo, keep evaluation outputs pre-generated beforehand.

---

## 11. Minimal Command Set (Fastest End-to-End)

```powershell
py -m pip install -r requirements.txt
py scripts\download_data.py --dataset chest_xray --sample-only
py scripts\train.py --mode standard
py scripts\evaluate.py --model-path models\saved\best_model.pth
py flask_app\app.py --model-path models\saved\best_model.pth --dataset-type chest_xray
```
