import shutil
import numpy as np
from pathlib import Path
from PIL import Image
from typing import Tuple, Optional
import logging
from sklearn.model_selection import train_test_split
from tqdm import tqdm

logger = logging.getLogger(__name__)


class ImagePreprocessor:
    """Resize and convert medical images to a uniform format."""

    def __init__(
        self,
        target_size: Tuple[int, int] = (224, 224),
        output_format: str = "RGB",
    ):
        self.target_size = target_size
        self.output_format = output_format

    # ------------------------------------------------------------------
    def preprocess_image(self, img_path: str) -> Optional[Image.Image]:
        try:
            img = Image.open(img_path).convert(self.output_format)
            img = img.resize(self.target_size, Image.Resampling.LANCZOS)
            return img
        except Exception as exc:
            logger.error(f"Error preprocessing {img_path}: {exc}")
            return None

    # ------------------------------------------------------------------
    def preprocess_directory(
        self,
        input_dir: str,
        output_dir: str,
        overwrite: bool = False,
    ) -> int:
        """Preprocess every image in *input_dir* and save to *output_dir*."""
        input_path  = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
        files = [f for f in input_path.rglob("*") if f.suffix.lower() in exts]

        processed = 0
        for img_file in tqdm(files, desc=f"Processing {input_dir}"):
            rel       = img_file.relative_to(input_path)
            out_file  = output_path / rel.with_suffix(".jpg")

            if out_file.exists() and not overwrite:
                processed += 1
                continue

            out_file.parent.mkdir(parents=True, exist_ok=True)
            img = self.preprocess_image(str(img_file))
            if img is not None:
                img.save(str(out_file), "JPEG", quality=95)
                processed += 1

        logger.info(f"Processed {processed}/{len(files)} images")
        return processed


# ──────────────────────────────────────────────────────────────────────────────

def split_dataset(
    data_dir: str,
    output_dir: str,
    train_ratio: float = 0.70,
    val_ratio: float   = 0.15,
    test_ratio: float  = 0.15,
    random_state: int  = 42,
) -> dict:
    """
    Walk *data_dir* (class sub-dirs at top level), split images into
    train/val/test and copy them to *output_dir/<split>/<class>/*.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "Split ratios must sum to 1.0"

    data_path   = Path(data_dir)
    output_path = Path(output_dir)
    stats       = {"train": 0, "val": 0, "test": 0}

    for class_dir in data_path.iterdir():
        if not class_dir.is_dir():
            continue

        images = (
            list(class_dir.glob("*.jpg"))
            + list(class_dir.glob("*.jpeg"))
            + list(class_dir.glob("*.png"))
        )
        if not images:
            continue

        train_val, test = train_test_split(
            images, test_size=test_ratio, random_state=random_state
        )
        val_adj = val_ratio / (train_ratio + val_ratio)
        train, val = train_test_split(
            train_val, test_size=val_adj, random_state=random_state
        )

        for split_name, files in (
            ("train", train), ("val", val), ("test", test)
        ):
            dest = output_path / split_name / class_dir.name
            dest.mkdir(parents=True, exist_ok=True)
            for src in files:
                shutil.copy2(str(src), str(dest / src.name))
            stats[split_name] += len(files)

        logger.info(
            f"'{class_dir.name}' — train={len(train)}, "
            f"val={len(val)}, test={len(test)}"
        )

    return stats
