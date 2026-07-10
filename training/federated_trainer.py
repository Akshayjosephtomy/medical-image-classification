import copy
import logging
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from training.homomorphic import HomomorphicEncryptionEngine
from training.privacy import DifferentialPrivacyEngine

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
class FederatedClient:
    """
    Simulated federated learning client (hospital node).

    Each client holds a local copy of the global model and trains
    on its private data partition.
    """

    def __init__(
        self,
        client_id: str,
        model: nn.Module,
        dataloader: DataLoader,
        config: dict,
        device: torch.device,
    ):
        self.client_id  = client_id
        self.model      = copy.deepcopy(model).to(device)
        self.dataloader = dataloader
        self.config     = config
        self.device     = device

    # ── Parameter exchange ────────────────────────────────────────────
    def set_parameters(self, parameters: List[np.ndarray]) -> None:
        state = OrderedDict(
            {
                k: torch.tensor(v).to(self.device)
                for k, v in zip(self.model.state_dict().keys(), parameters)
            }
        )
        self.model.load_state_dict(state, strict=True)

    def get_parameters(self) -> List[np.ndarray]:
        return [v.cpu().numpy() for v in self.model.state_dict().values()]

    # ── Local training ────────────────────────────────────────────────
    def train_local(
        self,
        epochs: int = 1,
        global_params: Optional[List[np.ndarray]] = None,
        global_state: Optional[Dict[str, np.ndarray]] = None,
        he_engine: Optional[HomomorphicEncryptionEngine] = None,
        mu: float = 0.0,
    ) -> Tuple[List[np.ndarray], int, Dict, Optional[Dict]]:
        """
        Train locally for *epochs* steps.

        Args:
            epochs:       Number of local epochs.
            global_params: Global model weights for FedProx regularisation.
            mu:           FedProx proximal coefficient (0 → plain FedAvg).

        Returns:
            (updated_params, num_samples, metrics_dict, encrypted_delta_payload)
        """
        self.model.train()
        optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.config.get("learning_rate", 1e-3),
        )
        criterion = nn.CrossEntropyLoss()
        dp_engine = None
        privacy_cfg = self.config.get("privacy", {})
        if privacy_cfg.get("use_differential_privacy", False):
            dp_engine = DifferentialPrivacyEngine(
                model=self.model,
                optimizer=optimizer,
                max_grad_norm=privacy_cfg.get("max_grad_norm", 1.0),
                noise_multiplier=privacy_cfg.get("noise_multiplier", 1.1),
                delta=privacy_cfg.get("delta", 1e-5),
            )

        # Reference copy for FedProx
        global_model: Optional[nn.Module] = None
        if mu > 0 and global_params is not None:
            global_model = copy.deepcopy(self.model)
            gstate = OrderedDict(
                {
                    k: torch.tensor(v).to(self.device)
                    for k, v in zip(
                        global_model.state_dict().keys(), global_params
                    )
                }
            )
            global_model.load_state_dict(gstate)

        total_loss = correct = total = 0

        for _ in range(epochs):
            for images, labels in self.dataloader:
                images = images.to(self.device)
                labels = labels.to(self.device)

                optimizer.zero_grad()
                outputs = self.model(images)
                loss    = criterion(outputs, labels)

                # FedProx proximal term
                if mu > 0 and global_model is not None:
                    prox = sum(
                        (mu / 2) * (lp - gp).norm() ** 2
                        for lp, gp in zip(
                            self.model.parameters(),
                            global_model.parameters(),
                        )
                    )
                    loss = loss + prox

                loss.backward()
                if dp_engine is not None:
                    dp_engine.step()
                else:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), max_norm=1.0
                    )
                    optimizer.step()

                total_loss += loss.item()
                correct    += (outputs.argmax(1) == labels).sum().item()
                total      += labels.size(0)

        n_batches = len(self.dataloader) * epochs
        metrics = {
            "loss":     total_loss / max(n_batches, 1),
            "accuracy": correct / max(total, 1),
        }
        local_params = self.get_parameters()

        encrypted_delta_payload = None
        if he_engine is not None and global_state is not None:
            state_keys = list(self.model.state_dict().keys())
            local_state = {
                k: v for k, v in zip(state_keys, local_params)
            }
            encrypted_delta_payload = he_engine.encrypt_delta(
                global_state=global_state,
                local_state=local_state,
            )

        return (
            local_params,
            len(self.dataloader.dataset),
            metrics,
            encrypted_delta_payload,
        )


# ──────────────────────────────────────────────────────────────────────────────
class FederatedServer:
    """
    Coordinates federated training across clients.

    Supported strategies:
    - ``"fedavg"``  — Federated Averaging (McMahan et al., 2017)
    - ``"fedprox"`` — FedProx  (Li et al., 2020)
    """

    def __init__(
        self,
        model: nn.Module,
        config: dict,
        device: torch.device,
    ):
        self.model  = model.to(device)
        self.config = config
        self.device = device
        self.he_engine: Optional[HomomorphicEncryptionEngine] = None

        enc_cfg = self.config.get("encryption", {})
        if enc_cfg.get("use_homomorphic_encryption", False):
            self.he_engine = HomomorphicEncryptionEngine(
                key_length=enc_cfg.get("key_length", 1024),
                scale=enc_cfg.get("scale", 10_000),
                target_parameter_patterns=enc_cfg.get(
                    "target_parameter_patterns",
                    ["classifier.4.weight", "classifier.4.bias"],
                ),
            )

    # ── Global parameter helpers ──────────────────────────────────────
    def get_global_parameters(self) -> List[np.ndarray]:
        return [v.cpu().numpy() for v in self.model.state_dict().values()]

    def _set_global_parameters(self, params: List[np.ndarray]) -> None:
        state = OrderedDict(
            {
                k: torch.tensor(v).to(self.device)
                for k, v in zip(self.model.state_dict().keys(), params)
            }
        )
        self.model.load_state_dict(state)

    # ── FedAvg aggregation ────────────────────────────────────────────
    @staticmethod
    def _fedavg(
        client_params: List[List[np.ndarray]],
        weights: List[int],
    ) -> List[np.ndarray]:
        total = sum(weights)
        agg: List[np.ndarray] = []

        for i, first_param in enumerate(client_params[0]):
            # Integer-valued state tensors (e.g., BN counters) should not
            # be floating-averaged.
            if np.issubdtype(first_param.dtype, np.integer):
                agg.append(first_param.copy())
                continue

            accum = np.zeros_like(first_param, dtype=np.float64)
            for params, w in zip(client_params, weights):
                accum += (w / total) * params[i].astype(np.float64)
            agg.append(accum.astype(first_param.dtype))

        return agg

    # ── Global evaluation ─────────────────────────────────────────────
    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> Tuple[float, float]:
        self.model.eval()
        criterion  = nn.CrossEntropyLoss()
        total_loss = correct = total = 0

        for images, labels in loader:
            images, labels = images.to(self.device), labels.to(self.device)
            out  = self.model(images)
            loss = criterion(out, labels)
            total_loss += loss.item()
            correct    += (out.argmax(1) == labels).sum().item()
            total      += labels.size(0)

        return total_loss / len(loader), correct / total

    # ── Main training loop ────────────────────────────────────────────
    def federated_train(
        self,
        clients:       List[FederatedClient],
        num_rounds:    int,
        fraction_fit:  float = 0.8,
        local_epochs:  int   = 3,
        test_loader:   Optional[DataLoader] = None,
        strategy:      str   = "fedavg",
        mu:            float = 0.1,
    ) -> Dict:
        history: Dict[str, list] = {
            "round":        [],
            "global_loss":  [],
            "global_acc":   [],
            "client_losses":[],
            "client_accs":  [],
        }
        n_select = max(1, int(fraction_fit * len(clients)))
        logger.info(
            f"Federated training - {num_rounds} rounds, "
            f"{len(clients)} clients, strategy={strategy}"
        )

        for rnd in range(1, num_rounds + 1):
            logger.info(f"\n--- Round {rnd}/{num_rounds} ---")
            selected     = np.random.choice(
                clients, size=n_select, replace=False
            ).tolist()
            global_params = self.get_global_parameters()
            state_keys = list(self.model.state_dict().keys())
            global_state = {
                k: v for k, v in zip(state_keys, global_params)
            }

            all_params  : List[List[np.ndarray]] = []
            all_weights : List[int]               = []
            all_metrics : List[Dict]              = []
            all_enc_deltas: List[Dict]            = []

            for client in tqdm(selected, desc="Clients"):
                client.set_parameters(global_params)
                params, n, metrics, enc_payload = client.train_local(
                    epochs=local_epochs,
                    global_params=global_params if strategy == "fedprox" else None,
                    global_state=global_state,
                    he_engine=self.he_engine,
                    mu=mu if strategy == "fedprox" else 0.0,
                )
                all_params.append(params)
                all_weights.append(n)
                all_metrics.append(metrics)
                if enc_payload is not None:
                    all_enc_deltas.append(enc_payload)
                logger.info(
                    f"  {client.client_id}: "
                    f"loss={metrics['loss']:.4f}  "
                    f"acc={metrics['accuracy']:.4f}"
                )

            # Aggregate & update global model
            agg_params = self._fedavg(all_params, all_weights)

            if self.he_engine is not None and all_enc_deltas:
                dec_deltas = self.he_engine.aggregate_encrypted_deltas(
                    encrypted_payloads=all_enc_deltas,
                    weights=all_weights,
                )
                for i, name in enumerate(state_keys):
                    if name in dec_deltas and not np.issubdtype(
                        agg_params[i].dtype, np.integer
                    ):
                        agg_params[i] = (
                            global_params[i].astype(np.float64)
                            + dec_deltas[name].astype(np.float64)
                        ).astype(agg_params[i].dtype)

            self._set_global_parameters(agg_params)

            g_loss = g_acc = 0.0
            if test_loader is not None:
                g_loss, g_acc = self.evaluate(test_loader)
                logger.info(
                    f"  Global - loss={g_loss:.4f}  acc={g_acc:.4f}"
                )

            history["round"].append(rnd)
            history["global_loss"].append(g_loss)
            history["global_acc"].append(g_acc)
            history["client_losses"].append(
                [m["loss"] for m in all_metrics]
            )
            history["client_accs"].append(
                [m["accuracy"] for m in all_metrics]
            )

        logger.info("Federated training complete.")
        return history
