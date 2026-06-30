"""
Flask web application for Medical Image Classification.

Features
────────
- Image upload (PNG / JPG / JPEG, max 16 MB)
- ResNet50 inference with class probabilities
- Grad-CAM overlay returned as base64-encoded PNG
- REST API endpoint  POST /api/predict
- Dashboard at /dashboard (reads results/metrics.json)
"""

import base64
import io
import json
import logging
import os
import secrets
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
from flask import (
    Flask,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    url_for,
)
from PIL import Image
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

# ── Project imports ────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ── App setup ──────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get(
    "SECRET_KEY", secrets.token_hex(32)
)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024   # 16 MB
app.config["UPLOAD_FOLDER"] = str(
    Path(__file__).parent / "uploads"
)
Path(app.config["UPLOAD_FOLDER"]).mkdir(parents=True, exist_ok=True)

ALLOWED_EXT = {"png", "jpg", "jpeg"}

# ── Lazy globals (populated by load_model) ─────────────────────────────────────
_model       = None
_device      = None
_class_names = []
_transform   = None
_gradcam     = None
_model_is_trained = False
_model_source = ""

RESULTS_DIR = Path(__file__).parent.parent / "results"
HISTORY_PATH = RESULTS_DIR / "prediction_history.jsonl"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ── Helper utilities ───────────────────────────────────────────────────────────
def _allowed(filename: str) -> bool:
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT
    )


def load_model(
    model_path: str,
    dataset_type: str = "chest_xray",
) -> None:
    """Initialise model, transform, and Grad-CAM; called at startup."""
    global _model, _device, _class_names, _transform, _gradcam
    global _model_is_trained, _model_source

    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _class_names = {
        "chest_xray": ["NORMAL", "PNEUMONIA"],
        "brain_mri":  ["No Tumor", "Tumor"],
    }.get(dataset_type, ["Class 0", "Class 1"])

    from data.dataset import get_transforms
    from models.resnet_model import ResNet50Classifier
    from xai.gradcam import GradCAM

    _model = ResNet50Classifier(
        num_classes=len(_class_names), pretrained=False
    )

    if os.path.exists(model_path):
        ck = torch.load(model_path, map_location=_device)
        state = ck.get("model_state_dict", ck)
        _model.load_state_dict(state)
        _model_is_trained = True
        _model_source = model_path
        logger.info(f"Model loaded from {model_path}")
    else:
        _model_is_trained = False
        _model_source = "untrained_weights"
        logger.warning(
            f"Checkpoint not found at {model_path}. Using untrained weights."
        )

    _model = _model.to(_device).eval()
    _transform = get_transforms("test")
    _gradcam   = GradCAM(_model, _model.get_layer4())


def _preprocess(image_bytes: bytes):
    """Return (input_tensor, original_array_224)."""
    try:
        pil = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as exc:
        raise ValueError("Invalid or corrupt image file.") from exc
    orig = np.array(pil.resize((224, 224)))
    tensor = _transform(pil).unsqueeze(0)
    return tensor, orig


def _gradcam_b64(tensor: torch.Tensor, orig: np.ndarray) -> str:
    """Generate Grad-CAM overlay; return data-URI string."""
    if _gradcam is None:
        return ""
    try:
        cam, _, _ = _gradcam.generate(tensor.to(_device))
        h, w = orig.shape[:2]
        cam_r = cv2.resize(cam, (w, h))
        heat  = cv2.applyColorMap(np.uint8(255 * cam_r), cv2.COLORMAP_JET)
        heat  = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
        overlay = np.clip(0.6 * orig + 0.4 * heat, 0, 255).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(overlay).save(buf, format="PNG")
        return "data:image/png;base64," + base64.b64encode(
            buf.getvalue()
        ).decode()
    except Exception as exc:
        logger.error(f"Grad-CAM error: {exc}")
        return ""


def _img_to_b64(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(
        buf.getvalue()
    ).decode()


def _save_prediction_history(entry: dict) -> None:
    """Append a prediction record to JSONL history."""
    try:
        with open(HISTORY_PATH, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
    except Exception as exc:
        logger.error(f"Failed to save prediction history: {exc}")


def _read_recent_history(limit: int = 25) -> list:
    """Read the latest prediction records from JSONL history."""
    if not HISTORY_PATH.exists():
        return []
    rows = []
    try:
        with open(HISTORY_PATH, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    except Exception as exc:
        logger.error(f"Failed to read prediction history: {exc}")
        return []
    return list(reversed(rows[-limit:]))


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.route("/")
def index():
    return render_template(
        "index.html",
        class_names=_class_names,
        model_is_trained=_model_is_trained,
    )


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        flash("No file uploaded.", "error")
        return redirect(url_for("index"))

    f = request.files["file"]
    if not f.filename:
        flash("No file selected.", "error")
        return redirect(url_for("index"))

    if not _allowed(f.filename):
        flash("Unsupported file type. Use PNG, JPG or JPEG.", "error")
        return redirect(url_for("index"))

    try:
        raw = f.read()
        if not raw:
            flash("Empty file.", "error")
            return redirect(url_for("index"))

        tensor, orig = _preprocess(raw)

        with torch.no_grad():
            out   = _model(tensor.to(_device))
            probs = torch.softmax(out, dim=1)[0]

        pred_idx   = int(probs.argmax().item())
        confidence = float(probs[pred_idx].item())
        class_probs = {
            name: float(probs[i].item())
            for i, name in enumerate(_class_names)
        }

        history_entry = {
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "source": "web",
            "filename": secure_filename(f.filename),
            "prediction": _class_names[pred_idx],
            "confidence": round(confidence, 6),
            "probabilities": {k: round(v, 6) for k, v in class_probs.items()},
            "model_trained": _model_is_trained,
            "model_source": _model_source,
        }
        _save_prediction_history(history_entry)

        return render_template(
            "result.html",
            predicted_class=_class_names[pred_idx],
            confidence=f"{confidence:.1%}",
            class_probs=class_probs,
            gradcam_image=_gradcam_b64(tensor, orig),
            original_image=_img_to_b64(orig),
            is_disease=(pred_idx != 0),
            model_is_trained=_model_is_trained,
        )

    except RequestEntityTooLarge:
        flash("File exceeds 16 MB limit.", "error")
        return redirect(url_for("index"))
    except Exception as exc:
        logger.exception("Prediction error")
        flash(f"Processing error: {exc}", "error")
        return redirect(url_for("index"))


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """JSON REST endpoint."""
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    f = request.files["file"]
    if not _allowed(f.filename or ""):
        return jsonify({"error": "Invalid file type"}), 400

    try:
        tensor, _ = _preprocess(f.read())
        with torch.no_grad():
            out   = _model(tensor.to(_device))
            probs = torch.softmax(out, dim=1)[0]

        pred_idx = int(probs.argmax().item())
        confidence = float(probs[pred_idx].item())
        class_probs = {
            n: round(float(probs[i].item()), 4)
            for i, n in enumerate(_class_names)
        }

        history_entry = {
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "source": "api",
            "filename": secure_filename(f.filename or ""),
            "prediction": _class_names[pred_idx],
            "confidence": round(confidence, 6),
            "probabilities": class_probs,
            "model_trained": _model_is_trained,
            "model_source": _model_source,
        }
        _save_prediction_history(history_entry)

        return jsonify({
            "prediction": _class_names[pred_idx],
            "confidence": round(confidence, 4),
            "probabilities": class_probs,
            "model_trained": _model_is_trained,
            "model_source": _model_source,
            "warning": (
                "Model checkpoint not loaded. Predictions are from untrained weights."
                if not _model_is_trained else None
            ),
        })
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        logger.exception("API prediction error")
        return jsonify({"error": str(exc)}), 500


@app.route("/dashboard")
def dashboard():
    metrics_path = Path(__file__).parent.parent / "results" / "metrics.json"
    metrics = {}
    if metrics_path.exists():
        with open(metrics_path) as fh:
            metrics = json.load(fh)
    recent_predictions = _read_recent_history(limit=20)
    return render_template(
        "dashboard.html",
        metrics=metrics,
        recent_predictions=recent_predictions,
        model_is_trained=_model_is_trained,
        model_source=_model_source,
    )


# ── Error handlers ─────────────────────────────────────────────────────────────
@app.errorhandler(413)
def too_large(_):
    flash("File exceeds 16 MB limit.", "error")
    return redirect(url_for("index"))


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path",   default="models/saved/best_model.pth")
    parser.add_argument("--dataset-type", default="chest_xray")
    parser.add_argument("--host",         default="127.0.0.1")
    parser.add_argument("--port",  type=int, default=5000)
    args = parser.parse_args()

    load_model(args.model_path, args.dataset_type)
    app.run(host=args.host, port=args.port, debug=False)
