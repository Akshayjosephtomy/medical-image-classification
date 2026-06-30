@echo off
REM ── Run this script once to install all dependencies ────────────────────────
SET PY=C:\Users\503368989\AppData\Local\Python\pythoncore-3.14-64\python.exe

echo Installing PyTorch (CPU)...
"%PY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

echo Installing remaining dependencies...
"%PY%" -m pip install flask flask-cors werkzeug opencv-python scikit-learn matplotlib seaborn pyyaml tqdm lime Pillow

echo.
echo === Creating synthetic sample data ===
"%PY%" scripts\download_data.py --dataset chest_xray --sample-only

echo.
echo === Launching Flask app ===
"%PY%" flask_app\app.py
