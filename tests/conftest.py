import io
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image


@pytest.fixture
def sample_image_bytes() -> bytes:
    arr = np.full((224, 224, 3), 128, dtype=np.uint8)
    buff = io.BytesIO()
    Image.fromarray(arr).save(buff, format="PNG")
    return buff.getvalue()


@pytest.fixture
def dummy_transform():
    def _transform(pil_img: Image.Image) -> torch.Tensor:
        img = pil_img.resize((224, 224))
        arr = np.array(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
        return torch.from_numpy(arr)

    return _transform


@pytest.fixture
def minimal_processed_dataset(tmp_path: Path):
    root = tmp_path / "processed"
    for split in ["train", "val", "test"]:
        for cls in ["NORMAL", "PNEUMONIA"]:
            d = root / split / cls
            d.mkdir(parents=True, exist_ok=True)
            for i in range(2):
                arr = np.full((64, 64, 3), i * 40 + 80, dtype=np.uint8)
                Image.fromarray(arr).save(d / f"img_{i}.jpg")
    return root
