import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
from pathlib import Path
from typing import Tuple, List, Optional, Dict
import logging

logger = logging.getLogger(__name__)


class MedicalImageDataset(Dataset):
    """
    Custom Dataset for medical image classification.
    Supports Chest X-ray (Pneumonia) and Brain MRI (Tumor) datasets.
    """

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        transform: Optional[transforms.Compose] = None,
        dataset_type: str = "chest_xray",
    ):
        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform
        self.dataset_type = dataset_type

        self._class_map: Dict[str, Dict[str, int]] = {
            "chest_xray": {"NORMAL": 0, "PNEUMONIA": 1},
            "brain_mri":  {"no_tumor": 0, "tumor": 1},
        }
        self.classes = self._class_map[dataset_type]
        self.images: List[Path] = []
        self.labels: List[int] = []
        self._load_data()
        logger.info(
            f"[{split}] Loaded {len(self.images)} images "
            f"({dataset_type})"
        )

    # ------------------------------------------------------------------
    def _load_data(self) -> None:
        split_dir = self.data_dir / self.split
        if not split_dir.exists():
            raise FileNotFoundError(
                f"Split directory not found: {split_dir}"
            )
        for class_name, class_idx in self.classes.items():
            class_dir = split_dir / class_name
            if not class_dir.exists():
                logger.warning(f"Class directory missing: {class_dir}")
                continue
            for ext in ("*.jpg", "*.jpeg", "*.png"):
                for img_path in class_dir.glob(ext):
                    self.images.append(img_path)
                    self.labels.append(class_idx)

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path = self.images[idx]
        label = self.labels[idx]
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception as exc:
            logger.error(f"Cannot load {img_path}: {exc}")
            image = Image.new("RGB", (224, 224), color=0)
        if self.transform:
            image = self.transform(image)
        return image, label

    # ------------------------------------------------------------------
    def get_class_weights(self) -> torch.Tensor:
        """Inverse-frequency weights for imbalanced datasets."""
        counts = np.bincount(self.labels)
        weights = 1.0 / counts
        return torch.FloatTensor(weights / weights.sum())

    def get_label_names(self) -> Dict[int, str]:
        return {v: k for k, v in self.classes.items()}


# ──────────────────────────────────────────────────────────────────────────────

def get_transforms(
    split: str,
    image_size: Tuple[int, int] = (224, 224),
) -> transforms.Compose:
    """Return augmentation pipeline for train / val / test splits."""
    mean = [0.485, 0.456, 0.406]   # ImageNet statistics
    std  = [0.229, 0.224, 0.225]

    if split == "train":
        return transforms.Compose([
            transforms.Resize((image_size[0] + 32, image_size[1] + 32)),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.1
            ),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])
    else:
        return transforms.Compose([
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])


# ──────────────────────────────────────────────────────────────────────────────

def create_dataloaders(
    data_dir: str,
    batch_size: int = 32,
    image_size: Tuple[int, int] = (224, 224),
    dataset_type: str = "chest_xray",
    num_workers: int = 4,
) -> Dict[str, DataLoader]:
    """Create DataLoaders for train / val / test splits."""
    loaders: Dict[str, DataLoader] = {}

    for split in ("train", "val", "test"):
        transform = get_transforms(split, image_size)
        try:
            ds = MedicalImageDataset(
                data_dir=data_dir,
                split=split,
                transform=transform,
                dataset_type=dataset_type,
            )
            loaders[split] = DataLoader(
                ds,
                batch_size=batch_size,
                shuffle=(split == "train"),
                num_workers=num_workers,
                pin_memory=torch.cuda.is_available(),
                drop_last=(split == "train"),
            )
        except FileNotFoundError as exc:
            logger.warning(f"Skipping split '{split}': {exc}")

    return loaders
