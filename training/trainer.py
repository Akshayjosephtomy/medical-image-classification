import time
import json
import logging
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.optim import Adam, SGD
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from training.privacy import DifferentialPrivacyEngine

logger = logging.getLogger(__name__)


class Trainer:
    """Centralised training loop for medical image classification."""

    def __init__(
        self,
        model: nn.Module,
        config: dict,
        device: Optional[torch.device] = None,
    ):
        self.model  = model
        self.config = config

        if device is None:
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        else:
            self.device = device

        self.model.to(self.device)
        logger.info(f"Training on: {self.device}")

        self.criterion  = nn.CrossEntropyLoss()
        self.optimizer  = self._make_optimizer()
        self.scheduler  = self._make_scheduler()
        self.dp_engine = None
        self.dp_enabled = False

        privacy_cfg = self.config.get("privacy", {})
        if privacy_cfg.get("use_differential_privacy", False):
            self.dp_engine = DifferentialPrivacyEngine(
                model=self.model,
                optimizer=self.optimizer,
                max_grad_norm=privacy_cfg.get("max_grad_norm", 1.0),
                noise_multiplier=privacy_cfg.get("noise_multiplier", 1.1),
                delta=privacy_cfg.get("delta", 1e-5),
            )
            self.dp_enabled = True
            logger.info(
                "Differential privacy enabled "
                f"(noise={privacy_cfg.get('noise_multiplier', 1.1)}, "
                f"clip={privacy_cfg.get('max_grad_norm', 1.0)})"
            )

        self.history: Dict[str, list] = {
            "train_loss": [], "train_acc": [],
            "val_loss":   [], "val_acc":   [],
        }
        self.best_val_acc      = 0.0
        self.early_stop_count  = 0

    # ── Builders ──────────────────────────────────────────────────────
    def _make_optimizer(self) -> torch.optim.Optimizer:
        lr   = self.config.get("learning_rate", 1e-3)
        wd   = self.config.get("weight_decay", 1e-4)
        name = self.config.get("optimizer", "adam").lower()
        if name == "adam":
            return Adam(self.model.parameters(), lr=lr, weight_decay=wd)
        elif name == "sgd":
            return SGD(
                self.model.parameters(), lr=lr,
                momentum=0.9, weight_decay=wd,
            )
        raise ValueError(f"Unknown optimizer: {name}")

    def _make_scheduler(self):
        name   = self.config.get("scheduler", "cosine").lower()
        epochs = self.config.get("epochs", 50)
        if name == "cosine":
            return CosineAnnealingLR(self.optimizer, T_max=epochs)
        elif name == "step":
            return StepLR(self.optimizer, step_size=10, gamma=0.1)
        return None

    # ── One-epoch routines ────────────────────────────────────────────
    def train_epoch(
        self, loader: DataLoader
    ) -> Tuple[float, float]:
        self.model.train()
        total_loss = correct = total = 0

        for images, labels in tqdm(loader, desc="Train", leave=False):
            images, labels = images.to(self.device), labels.to(self.device)

            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss    = self.criterion(outputs, labels)
            loss.backward()
            if self.dp_enabled and self.dp_engine is not None:
                self.dp_engine.step()
            else:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), max_norm=1.0
                )
                self.optimizer.step()

            total_loss += loss.item()
            correct    += (outputs.argmax(1) == labels).sum().item()
            total      += labels.size(0)

        return total_loss / len(loader), correct / total

    @torch.no_grad()
    def validate(self, loader: DataLoader) -> Tuple[float, float]:
        self.model.eval()
        total_loss = correct = total = 0

        for images, labels in tqdm(loader, desc="Val", leave=False):
            images, labels = images.to(self.device), labels.to(self.device)
            outputs = self.model(images)
            loss    = self.criterion(outputs, labels)
            total_loss += loss.item()
            correct    += (outputs.argmax(1) == labels).sum().item()
            total      += labels.size(0)

        return total_loss / len(loader), correct / total

    # ── Full training loop ────────────────────────────────────────────
    def train(
        self,
        train_loader: DataLoader,
        val_loader:   DataLoader,
        epochs:       int,
        save_dir:     str = "models/saved",
    ) -> Dict:
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        patience = self.config.get("early_stopping_patience", 10)
        t0 = time.time()

        logger.info(f"Starting training for {epochs} epochs...")

        for epoch in range(1, epochs + 1):
            tr_loss, tr_acc = self.train_epoch(train_loader)
            vl_loss, vl_acc = self.validate(val_loader)

            if self.scheduler:
                self.scheduler.step()

            self.history["train_loss"].append(tr_loss)
            self.history["train_acc"].append(tr_acc)
            self.history["val_loss"].append(vl_loss)
            self.history["val_acc"].append(vl_acc)

            logger.info(
                f"Epoch [{epoch:03d}/{epochs}] "
                f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | "
                f"val_loss={vl_loss:.4f}  val_acc={vl_acc:.4f}"
            )
            if self.dp_enabled and self.dp_engine is not None:
                eps, delta = self.dp_engine.privacy_spent(
                    num_samples=len(train_loader.dataset),
                    batch_size=self.config.get("batch_size", 32),
                )
                logger.info(f"  DP budget - epsilon={eps:.4f}, delta={delta}")

            if vl_acc > self.best_val_acc:
                self.best_val_acc   = vl_acc
                self.early_stop_count = 0
                self._save(save_path / "best_model.pth", epoch, vl_acc)
                logger.info(f"  New best saved (val_acc={vl_acc:.4f})")
            else:
                self.early_stop_count += 1
                if self.early_stop_count >= patience:
                    logger.info(f"Early stopping at epoch {epoch}")
                    break

        self._save(save_path / "final_model.pth", epochs, vl_acc)
        with open(save_path / "training_history.json", "w") as f:
            json.dump(self.history, f, indent=2)

        logger.info(
            f"Training done in {time.time() - t0:.1f}s. "
            f"Best val_acc={self.best_val_acc:.4f}"
        )
        return self.history

    # ── Checkpoint helpers ────────────────────────────────────────────
    def _save(self, path: Path, epoch: int, val_acc: float) -> None:
        torch.save(
            {
                "epoch":              epoch,
                "model_state_dict":   self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "val_acc":            val_acc,
                "history":            self.history,
            },
            str(path),
        )

    def load_checkpoint(self, path: str) -> int:
        ck = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ck["model_state_dict"])
        self.optimizer.load_state_dict(ck["optimizer_state_dict"])
        self.history = ck.get("history", self.history)
        return ck.get("epoch", 0)
