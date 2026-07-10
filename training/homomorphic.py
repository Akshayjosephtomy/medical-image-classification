"""
Homomorphic encryption helpers for federated model update aggregation.

This module uses Paillier additive homomorphic encryption (`phe`) so clients
can encrypt selected model deltas before sending them for server aggregation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class EncryptedTensor:
    shape: Tuple[int, ...]
    values: List


class HomomorphicEncryptionEngine:
    """Paillier HE engine for encrypting and aggregating model deltas."""

    def __init__(
        self,
        key_length: int = 1024,
        scale: int = 10_000,
        target_parameter_patterns: List[str] | None = None,
    ):
        try:
            from phe import paillier
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "`phe` is required for homomorphic encryption. "
                "Install dependencies from requirements.txt"
            ) from exc

        self._paillier = paillier
        self.public_key, self._private_key = paillier.generate_paillier_keypair(
            n_length=key_length
        )
        self.scale = int(scale)
        self.target_patterns = target_parameter_patterns or []
        logger.info(
            "HE enabled (Paillier, key_length=%s, scale=%s, patterns=%s)",
            key_length,
            self.scale,
            self.target_patterns,
        )

    def should_encrypt(self, param_name: str) -> bool:
        if not self.target_patterns:
            return False
        return any(pat in param_name for pat in self.target_patterns)

    def encrypt_delta(
        self,
        global_state: Dict[str, np.ndarray],
        local_state: Dict[str, np.ndarray],
    ) -> Dict[str, EncryptedTensor]:
        encrypted: Dict[str, EncryptedTensor] = {}
        for name, g_arr in global_state.items():
            if not self.should_encrypt(name):
                continue

            l_arr = local_state[name]
            delta = l_arr.astype(np.float64) - g_arr.astype(np.float64)
            flat = np.round(delta.reshape(-1) * self.scale).astype(np.int64)
            enc = [self.public_key.encrypt(int(v)) for v in flat]
            encrypted[name] = EncryptedTensor(shape=delta.shape, values=enc)
        return encrypted

    def aggregate_encrypted_deltas(
        self,
        encrypted_payloads: List[Dict[str, EncryptedTensor]],
        weights: List[int],
    ) -> Dict[str, np.ndarray]:
        """Return weighted average deltas as plaintext numpy arrays."""
        if not encrypted_payloads:
            return {}

        total_weight = max(sum(weights), 1)
        out: Dict[str, np.ndarray] = {}
        keys = encrypted_payloads[0].keys()

        for name in keys:
            first = encrypted_payloads[0][name]
            n_vals = len(first.values)
            accum = [None] * n_vals

            for payload, w in zip(encrypted_payloads, weights):
                vals = payload[name].values
                for i in range(n_vals):
                    term = vals[i] * int(w)
                    accum[i] = term if accum[i] is None else accum[i] + term

            dec = np.array(
                [self._private_key.decrypt(v) for v in accum],
                dtype=np.float64,
            )
            dec = (dec / self.scale) / total_weight
            out[name] = dec.reshape(first.shape)

        return out
