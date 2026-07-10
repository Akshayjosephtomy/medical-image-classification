#!/usr/bin/env python3
"""
Training entry-point for Medical Image Classification.

Modes
─────
  standard   — centralised training on the full dataset
  federated  — FedAvg / FedProx across simulated hospital clients

Usage
─────
  python scripts/train.py --mode standard
  python scripts/train.py --mode federated --config config/config.yaml
"""

import argparse
import logging
import sys
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.dataset import (
    MedicalImageDataset,
    create_dataloaders,
    get_transforms,
)
from data.federated_split import create_hospital_partitions
from models.resnet_model import get_model
from torch.utils.data import DataLoader
from training.federated_trainer import FederatedClient, FederatedServer
from training.trainer import Trainer

# ── Logging ────────────────────────────────────────────────────────────────────
Path("logs").mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/training.log"),
    ],
)
logger = logging.getLogger(__name__)


# ── Config helper ──────────────────────────────────────────────────────────────
def load_config(path: str = "config/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ── Standard training ──────────────────────────────────────────────────────────
def train_standard(cfg: dict) -> dict:
    logger.info("=== Standard (centralised) Training ===")
    dc, tc, mc = cfg["dataset"], cfg["training"], cfg["model"]

    loaders = create_dataloaders(
        data_dir=cfg["paths"]["data_processed"],
        batch_size=tc["batch_size"],
        image_size=tuple(dc["image_size"]),
        dataset_type=dc["name"],
    )
    if "train" not in loaders:
        raise RuntimeError(
            "Training data not found — run scripts/download_data.py first."
        )

    model = get_model(
        architecture=mc["architecture"],
        num_classes=dc["num_classes"],
        pretrained=mc["pretrained"],
        dropout=mc["dropout"],
        freeze_backbone=mc.get("freeze_backbone", False),
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model: {mc['architecture']} | trainable params: {n_params:,}")

    trainer_cfg = {**tc, "privacy": cfg.get("privacy", {})}
    trainer = Trainer(model, trainer_cfg)
    history = trainer.train(
        train_loader=loaders["train"],
        val_loader=loaders.get("val", loaders["train"]),
        epochs=tc["epochs"],
        save_dir=cfg["paths"]["models"],
    )
    logger.info("=== Standard Training Complete ===")
    return history


# ── Federated training ─────────────────────────────────────────────────────────
def train_federated(cfg: dict) -> dict:
    logger.info("=== Federated Learning Training ===")
    dc, tc, fc, mc, pc, ec = (
        cfg["dataset"],
        cfg["training"],
        cfg["federated"],
        cfg["model"],
        cfg.get("privacy", {}),
        cfg.get("encryption", {}),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Full training dataset -> partition across hospitals
    tr_transform = get_transforms("train", tuple(dc["image_size"]))
    full_ds = MedicalImageDataset(
        data_dir=cfg["paths"]["data_processed"],
        split="train",
        transform=tr_transform,
        dataset_type=dc["name"],
    )
    partitions = create_hospital_partitions(
        full_ds, full_ds.labels, num_hospitals=fc["num_clients"]
    )

    # Test loader for global evaluation
    te_transform = get_transforms("test", tuple(dc["image_size"]))
    try:
        test_ds = MedicalImageDataset(
            data_dir=cfg["paths"]["data_processed"],
            split="test",
            transform=te_transform,
            dataset_type=dc["name"],
        )
        test_loader = DataLoader(
            test_ds, batch_size=tc["batch_size"], shuffle=False, num_workers=4
        )
    except FileNotFoundError:
        test_loader = None
        logger.warning("Test set not found — skipping global evaluation.")

    # Global model + server
    global_model = get_model(
        architecture=mc["architecture"],
        num_classes=dc["num_classes"],
        pretrained=mc["pretrained"],
        dropout=mc["dropout"],
    )
    train_cfg = {**tc, "privacy": pc, "encryption": ec}
    server = FederatedServer(global_model, train_cfg, device)

    # Create clients
    clients = []
    for cid, subset in partitions.items():
        loader = DataLoader(
            subset, batch_size=tc["batch_size"], shuffle=True, num_workers=2
        )
        local_model = get_model(
            architecture=mc["architecture"],
            num_classes=dc["num_classes"],
            pretrained=False,
        )
        clients.append(
            FederatedClient(cid, local_model, loader, train_cfg, device)
        )
    logger.info(f"Created {len(clients)} federated clients")

    history = server.federated_train(
        clients=clients,
        num_rounds=fc["num_rounds"],
        fraction_fit=fc["fraction_fit"],
        local_epochs=fc["local_epochs"],
        test_loader=test_loader,
        strategy=fc.get("strategy", "fedavg"),
        mu=fc.get("proximal_mu", 0.1),
    )

    # Save global model
    out = Path(cfg["paths"]["models"])
    out.mkdir(parents=True, exist_ok=True)
    torch.save(server.model.state_dict(), out / "federated_model.pth")
    logger.info(f"Federated model saved to {out / 'federated_model.pth'}")
    logger.info("=== Federated Training Complete ===")
    return history


# ── CLI ────────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=["standard", "federated"],
        default="standard", help="Training mode"
    )
    parser.add_argument("--config", default="config/config.yaml")
    args = parser.parse_args()

    for d in ["logs", "models/saved", "results"]:
        Path(d).mkdir(parents=True, exist_ok=True)

    cfg = load_config(args.config)

    if args.mode == "standard":
        train_standard(cfg)
    else:
        train_federated(cfg)


if __name__ == "__main__":
    main()
