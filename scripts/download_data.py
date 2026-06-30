#!/usr/bin/env python3
"""
Dataset download and preparation script.

Usage
─────
  # Real data via Kaggle API
  python scripts/download_data.py --dataset chest_xray
  python scripts/download_data.py --dataset brain_mri

  # Synthetic data for quick local testing (no Kaggle needed)
  python scripts/download_data.py --dataset chest_xray --sample-only

Prerequisites (Kaggle download)
────────────────────────────────
  1. pip install kaggle
  2. Go to https://www.kaggle.com/account  → Create New API Token
  3. Place kaggle.json in  ~/.kaggle/kaggle.json  (Linux/Mac)
     or  C:/Users/<user>/.kaggle/kaggle.json  (Windows)
"""

import argparse
import logging
import os
import random
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)

DATASETS = {
    "chest_xray": {
        "kaggle": "paultimothymooney/chest-xray-pneumonia",
        "classes": ["NORMAL", "PNEUMONIA"],
        "desc":   "Chest X-ray Pneumonia (5,863 images)",
    },
    "brain_mri": {
        "kaggle": "navoneel/brain-mri-images-for-brain-tumor-detection",
        "classes": ["no_tumor", "tumor"],
        "raw_map": {"no": "no_tumor", "yes": "tumor"},
        "desc":   "Brain MRI Tumor Detection (253 images)",
    },
}


# ── Kaggle download ────────────────────────────────────────────────────────────
def kaggle_download(dataset: str, out_dir: str) -> bool:
    try:
        import kaggle
        os.makedirs(out_dir, exist_ok=True)
        logger.info(f"Downloading '{dataset}' from Kaggle...")
        kaggle.api.authenticate()
        kaggle.api.dataset_download_files(
            dataset, path=out_dir, unzip=True, quiet=False
        )
        logger.info("Download complete.")
        return True
    except ImportError:
        logger.error("kaggle not installed — run: pip install kaggle")
    except Exception as exc:
        logger.error(f"Download failed: {exc}")
        logger.info(
            f"Manual: visit https://www.kaggle.com/datasets/{dataset} "
            "and extract to data/raw/"
        )
    return False


# ── Organise helpers ───────────────────────────────────────────────────────────
def organise_chest_xray(raw_dir: str, proc_dir: str) -> None:
    from data.preprocessing import ImagePreprocessor

    logger.info("Organising Chest X-ray dataset...")
    raw  = Path(raw_dir)
    proc = Path(proc_dir)
    pp   = ImagePreprocessor()

    chest = raw / "chest_xray" if (raw / "chest_xray").exists() else raw

    for split in ("train", "val", "test"):
        split_src = chest / split
        if not split_src.exists():
            continue
        for cls_dir in split_src.iterdir():
            if cls_dir.is_dir():
                pp.preprocess_directory(
                    str(cls_dir),
                    str(proc / split / cls_dir.name),
                )

    # Build val split from train if missing
    val_dir = proc / "val"
    if not val_dir.exists() or not any(val_dir.iterdir()):
        logger.info("Creating val split from train...")
        _split_val(str(proc / "train"), str(val_dir))

    logger.info("Chest X-ray ready.")


def organise_brain_mri(raw_dir: str, proc_dir: str) -> None:
    from data.preprocessing import ImagePreprocessor, split_dataset

    logger.info("Organising Brain MRI dataset...")
    raw  = Path(raw_dir)
    proc = Path(proc_dir)
    pp   = ImagePreprocessor()
    tmp  = proc / "_tmp"
    rename = {"no": "no_tumor", "yes": "tumor"}

    brain_root = raw
    for cand in ("brain_tumor_dataset", "brain-tumor-detection"):
        if (raw / cand).exists():
            brain_root = raw / cand
            break

    for cls_dir in brain_root.iterdir():
        if cls_dir.is_dir():
            name = rename.get(cls_dir.name, cls_dir.name)
            pp.preprocess_directory(str(cls_dir), str(tmp / name))

    split_dataset(str(tmp), str(proc))
    if tmp.exists():
        shutil.rmtree(tmp)
    logger.info("Brain MRI ready.")


def _split_val(train_dir: str, val_dir: str, ratio: float = 0.15) -> None:
    for cls_dir in Path(train_dir).iterdir():
        if not cls_dir.is_dir():
            continue
        imgs = list(cls_dir.glob("*.jpg")) + list(cls_dir.glob("*.png"))
        random.shuffle(imgs)
        n = max(1, int(len(imgs) * ratio))
        vd = Path(val_dir) / cls_dir.name
        vd.mkdir(parents=True, exist_ok=True)
        for img in imgs[:n]:
            shutil.move(str(img), str(vd / img.name))
        logger.info(f"  Moved {n} '{cls_dir.name}' images to val")


# ── Synthetic sample data ──────────────────────────────────────────────────────
def create_samples(dataset_type: str, out_dir: str) -> None:
    """Create tiny synthetic dataset for smoke-testing without real data."""
    logger.info(f"Creating synthetic sample data ({dataset_type})...")

    cfg = DATASETS[dataset_type]
    ratios = {"train": 0.70, "val": 0.15, "test": 0.15}
    totals = {c: 30 for c in cfg["classes"]}

    rng = np.random.default_rng(0)
    for split, r in ratios.items():
        for cls in cfg["classes"]:
            count = max(1, int(totals[cls] * r))
            dst   = Path(out_dir) / split / cls
            dst.mkdir(parents=True, exist_ok=True)
            for i in range(count):
                arr = rng.integers(50, 200, (224, 224, 3), dtype=np.uint8)
                # Rough circular "organ" structure
                Y, X = np.ogrid[:224, :224]
                mask = (X - 112) ** 2 + (Y - 112) ** 2 < 80 ** 2
                arr[mask] = np.clip(arr[mask].astype(int) * 1.3, 0, 255).astype(np.uint8)
                Image.fromarray(arr).save(str(dst / f"sample_{i:04d}.jpg"))

    logger.info(f"Synthetic data saved to {out_dir}")
    logger.warning("This is SYNTHETIC data for testing only — not real medical images.")


# ── CLI ────────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["chest_xray", "brain_mri"],
                        default="chest_xray")
    parser.add_argument("--raw-dir",       default="data/raw")
    parser.add_argument("--processed-dir", default="data/processed")
    parser.add_argument("--sample-only", action="store_true",
                        help="Create synthetic data instead of downloading")
    args = parser.parse_args()

    Path(args.raw_dir).mkdir(parents=True, exist_ok=True)
    Path(args.processed_dir).mkdir(parents=True, exist_ok=True)

    info = DATASETS[args.dataset]
    logger.info(f"Dataset: {info['desc']}")

    if args.sample_only:
        create_samples(args.dataset, args.processed_dir)
        return

    ok = kaggle_download(info["kaggle"], args.raw_dir)
    if ok:
        if args.dataset == "chest_xray":
            organise_chest_xray(args.raw_dir, args.processed_dir)
        else:
            organise_brain_mri(args.raw_dir, args.processed_dir)
        logger.info(f"Dataset ready at {args.processed_dir}")
    else:
        logger.info(
            f"\nTo use synthetic data for testing:\n"
            f"  python scripts/download_data.py "
            f"--dataset {args.dataset} --sample-only"
        )


if __name__ == "__main__":
    main()
