#!/usr/bin/env python3
"""
Evaluation + XAI generation script.

Usage
─────
  python scripts/evaluate.py
  python scripts/evaluate.py --model-path models/saved/best_model.pth
"""

import argparse
import logging
import os
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.dataset import MedicalImageDataset, create_dataloaders, get_transforms
from evaluation.metrics import ModelEvaluator
from models.resnet_model import get_model
from xai.gradcam import GradCAM, GradCAMPlusPlus
from xai.lime_explainer import LIMEImageExplainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(path: str = "config/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def run_evaluation(cfg: dict, model_path: str) -> dict:
    logger.info("=== Model Evaluation ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dc, mc = cfg["dataset"], cfg["model"]
    dataset_name = dc["name"]
    class_names  = dc["classes"].get(dataset_name, ["Class 0", "Class 1"])

    # Load model
    model = get_model(
        architecture=mc["architecture"],
        num_classes=dc["num_classes"],
        pretrained=False,
    )
    ck = torch.load(model_path, map_location=device)
    model.load_state_dict(ck.get("model_state_dict", ck))
    model = model.to(device).eval()
    logger.info(f"Loaded checkpoint: {model_path}")

    # Test loader
    loaders = create_dataloaders(
        data_dir=cfg["paths"]["data_processed"],
        batch_size=cfg["training"]["batch_size"],
        image_size=tuple(dc["image_size"]),
        dataset_type=dataset_name,
    )
    if "test" not in loaders:
        logger.error("Test split not found — aborting.")
        return {}

    results_dir = Path(cfg["paths"]["results"])
    results_dir.mkdir(parents=True, exist_ok=True)

    evaluator = ModelEvaluator(model, device, class_names)
    metrics   = evaluator.full_evaluation(
        loaders["test"], save_dir=str(results_dir)
    )

    logger.info(f"  Accuracy  : {metrics['accuracy']:.4f}")
    logger.info(f"  F1        : {metrics['f1_score']:.4f}")
    logger.info(f"  Precision : {metrics['precision']:.4f}")
    logger.info(f"  Recall    : {metrics['recall']:.4f}")
    if "roc_auc" in metrics:
        logger.info(f"  ROC-AUC   : {metrics['roc_auc']:.4f}")

    # XAI
    _generate_xai(model, cfg, class_names, device,
                  str(results_dir / "xai"))

    # Copy plots to Flask static so the dashboard can show them
    flask_static = Path("flask_app/static/results")
    flask_static.mkdir(parents=True, exist_ok=True)
    for fname in ("confusion_matrix.png", "roc_curve.png"):
        src = results_dir / fname
        if src.exists():
            shutil.copy2(src, flask_static / fname)

    logger.info("=== Evaluation Complete ===")
    return metrics


def _generate_xai(
    model,
    cfg: dict,
    class_names: list,
    device: torch.device,
    save_dir: str,
    n_samples: int = 4,
) -> None:
    logger.info("Generating XAI visualisations...")
    xai_dir = Path(save_dir)
    xai_dir.mkdir(parents=True, exist_ok=True)

    test_dir = Path(cfg["paths"]["data_processed"]) / "test"
    if not test_dir.exists():
        logger.warning("Test dir missing — skipping XAI.")
        return

    # Collect a few sample images
    samples = []
    for cls_dir in test_dir.iterdir():
        if cls_dir.is_dir():
            imgs = (
                list(cls_dir.glob("*.jpg"))[:2]
                + list(cls_dir.glob("*.png"))[:2]
            )
            samples.extend(imgs[:2])
        if len(samples) >= n_samples:
            break

    transform = get_transforms("test", tuple(cfg["dataset"]["image_size"]))

    xcfg = cfg.get("xai", {})

    use_gradcam = xcfg.get("use_gradcam", True)
    gc = gpp = None
    if use_gradcam:
        if hasattr(model, "get_layer4"):
            gc = GradCAM(model, model.get_layer4())
            gpp = GradCAMPlusPlus(model, model.get_layer4())
        else:
            logger.warning("Model has no get_layer4() — skipping Grad-CAM.")

    use_lime = xcfg.get("use_lime", True)
    lime = None
    if use_lime:
        lime = LIMEImageExplainer(
            model=model,
            device=device,
            transform=transform,
            num_samples=xcfg.get("num_samples_lime", 1000),
        )

    for i, img_path in enumerate(samples[:n_samples]):
        try:
            pil  = Image.open(img_path).convert("RGB")
            orig = np.array(pil.resize((224, 224)))
            inp  = transform(pil).unsqueeze(0).to(device)

            if gc is not None and gpp is not None:
                gc.visualize(
                    inp, orig, class_names,
                    save_path=str(xai_dir / f"gradcam_{i + 1}.png"),
                )
                plt.close("all")

                gpp.visualize(
                    inp, orig, class_names,
                    save_path=str(xai_dir / f"gradcampp_{i + 1}.png"),
                )
                plt.close("all")

            if lime is not None:
                lime.visualize(
                    orig,
                    class_names,
                    save_path=str(xai_dir / f"lime_{i + 1}.png"),
                )
                plt.close("all")

            logger.info(f"  XAI saved for sample {i + 1}")
        except Exception as exc:
            logger.error(f"  XAI error on {img_path}: {exc}")

    if gc is not None:
        gc.remove_hooks()
    if gpp is not None:
        gpp.remove_hooks()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path", default="models/saved/best_model.pth"
    )
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()

    Path("results").mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.config)
    run_evaluation(cfg, args.model_path)


if __name__ == "__main__":
    main()
