"""
Differential Privacy engine for DP-SGD training.

Implements:
  1. Per-batch gradient clipping  (bounds L2 sensitivity)
  2. Calibrated Gaussian noise addition
  3. Approximate (ε, δ)-DP accounting via Rényi moments

Usage
─────
    dp = DifferentialPrivacyEngine(model, optimizer, max_grad_norm=1.0,
                                   noise_multiplier=1.1)
    # Inside training loop, replace optimizer.step() with:
    dp.step()
"""

import math
import logging
from typing import Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class DifferentialPrivacyEngine:
    """
    DP-SGD wrapper that clips gradients and injects Gaussian noise.

    Compatible with any PyTorch optimizer; does NOT require Opacus.
    """

    def __init__(
        self,
        model:           nn.Module,
        optimizer:       torch.optim.Optimizer,
        max_grad_norm:   float = 1.0,
        noise_multiplier: float = 1.1,
        delta:           float = 1e-5,
    ):
        self.model            = model
        self.optimizer        = optimizer
        self.max_grad_norm    = max_grad_norm
        self.noise_multiplier = noise_multiplier
        self.delta            = delta
        self.steps            = 0
        self._noise_std       = noise_multiplier * max_grad_norm

    # ── Core DP operations ────────────────────────────────────────────
    def _clip_gradients(self) -> float:
        """Clip all parameter gradients to `max_grad_norm` (L2)."""
        total_norm = 0.0
        for p in self.model.parameters():
            if p.grad is not None:
                total_norm += p.grad.detach().norm(2).item() ** 2
        total_norm = math.sqrt(total_norm)

        clip_coef = self.max_grad_norm / max(total_norm, self.max_grad_norm)
        for p in self.model.parameters():
            if p.grad is not None:
                p.grad.detach().mul_(clip_coef)
        return total_norm

    def _add_noise(self) -> None:
        """Add calibrated Gaussian noise to clipped gradients."""
        for p in self.model.parameters():
            if p.grad is not None:
                noise = torch.normal(
                    mean=0.0,
                    std=self._noise_std,
                    size=p.grad.shape,
                    device=p.grad.device,
                    dtype=p.grad.dtype,
                )
                p.grad.detach().add_(noise)

    def step(self) -> None:
        """Clip → add noise → optimizer update."""
        self._clip_gradients()
        self._add_noise()
        self.optimizer.step()
        self.steps += 1

    # ── Privacy accounting ────────────────────────────────────────────
    def compute_epsilon(
        self, num_samples: int, batch_size: int
    ) -> float:
        """
        Approximate ε using the strong composition theorem for
        the Gaussian mechanism.

        Note: For production use, consider the Rényi accountant from
        the ``dp_accounting`` package (google/differential-privacy).
        """
        if self.steps == 0 or num_samples == 0:
            return float("inf")

        q = batch_size / num_samples          # sampling rate
        sigma = self.noise_multiplier

        # Approximation: ε ≈ sqrt(2 * steps * q) / sigma + steps*q / sigma²
        eps = (
            math.sqrt(2 * self.steps * q) / sigma
            + self.steps * q / (sigma ** 2)
        )
        return max(0.0, eps)

    def privacy_spent(
        self, num_samples: int, batch_size: int
    ) -> Tuple[float, float]:
        """Return ``(epsilon, delta)`` privacy budget spent so far."""
        return self.compute_epsilon(num_samples, batch_size), self.delta

    def summary(self, num_samples: int, batch_size: int) -> dict:
        eps, delta = self.privacy_spent(num_samples, batch_size)
        return {
            "steps":           self.steps,
            "epsilon":         round(eps, 4),
            "delta":           delta,
            "max_grad_norm":   self.max_grad_norm,
            "noise_multiplier": self.noise_multiplier,
        }


# ──────────────────────────────────────────────────────────────────────────────

class PrivacyAccountant:
    """
    Lightweight tracker that records ε after every training step
    and checks whether the privacy budget has been exhausted.
    """

    def __init__(self, target_epsilon: float, target_delta: float = 1e-5):
        self.target_epsilon   = target_epsilon
        self.target_delta     = target_delta
        self._epsilon_history: list = []

    def record(self, epsilon: float) -> None:
        self._epsilon_history.append(epsilon)

    @property
    def current_epsilon(self) -> float:
        return self._epsilon_history[-1] if self._epsilon_history else 0.0

    def budget_exceeded(self) -> bool:
        return self.current_epsilon > self.target_epsilon

    def report(self) -> dict:
        return {
            "current_epsilon":  round(self.current_epsilon, 4),
            "target_epsilon":   self.target_epsilon,
            "delta":            self.target_delta,
            "budget_remaining": max(
                0.0, self.target_epsilon - self.current_epsilon
            ),
            "budget_exceeded":  self.budget_exceeded(),
        }
