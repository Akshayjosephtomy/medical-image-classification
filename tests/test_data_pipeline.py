from pathlib import Path

from PIL import Image

from data.dataset import MedicalImageDataset, create_dataloaders
from data.preprocessing import ImagePreprocessor, split_dataset


def test_medical_dataset_loads_images(minimal_processed_dataset):
    ds = MedicalImageDataset(
        data_dir=str(minimal_processed_dataset),
        split="train",
        dataset_type="chest_xray",
    )
    assert len(ds) == 4
    x, y = ds[0]
    assert y in (0, 1)


def test_create_dataloaders_has_all_splits(minimal_processed_dataset):
    loaders = create_dataloaders(
        data_dir=str(minimal_processed_dataset),
        batch_size=2,
        dataset_type="chest_xray",
        num_workers=0,
    )
    assert set(loaders.keys()) == {"train", "val", "test"}


def test_preprocess_image_invalid_path_returns_none(tmp_path):
    pp = ImagePreprocessor(target_size=(224, 224))
    out = pp.preprocess_image(str(tmp_path / "does_not_exist.jpg"))
    assert out is None


def test_split_dataset_creates_train_val_test(tmp_path: Path):
    src = tmp_path / "src"
    for cls in ["NORMAL", "PNEUMONIA"]:
        d = src / cls
        d.mkdir(parents=True)
        for i in range(6):
            Image.new("RGB", (32, 32), color=(i * 10, i * 10, i * 10)).save(
                d / f"{cls}_{i}.jpg"
            )

    out = tmp_path / "out"
    stats = split_dataset(str(src), str(out), train_ratio=0.5, val_ratio=0.25, test_ratio=0.25)

    assert stats["train"] > 0
    assert stats["val"] > 0
    assert stats["test"] > 0
    assert (out / "train").exists()
    assert (out / "val").exists()
    assert (out / "test").exists()
