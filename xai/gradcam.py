"""
Gradient-weighted Class Activation Mapping (Grad-CAM) and Grad-CAM++.

References
──────────
Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via
Gradient-based Localization", ICCV 2017.

Chattopadhay et al., "Grad-CAM++: Generalized Gradient-Based Visual
Explanations for Deep Convolutional Networks", WACV 2018.
"""

import logging
from typing import List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class GradCAM:
    """
    Produces a class-discriminative localisation map for a given
    input image by back-propagating the class score through the
    *target_layer* activations.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model        = model
        self.target_layer = target_layer
        self.activations: Optional[torch.Tensor] = None
        self.gradients:   Optional[torch.Tensor] = None
        self._hooks: list = []
        self._register_hooks()

    # ── Hook registration ─────────────────────────────────────────────
    def _register_hooks(self) -> None:
        def fwd_hook(_, _input, output):
            self.activations = output.detach().clone()

        def bwd_hook(_, _grad_in, grad_out):
            self.gradients = grad_out[0].detach().clone()

        self._hooks.append(
            self.target_layer.register_forward_hook(fwd_hook)
        )
        self._hooks.append(
            self.target_layer.register_full_backward_hook(bwd_hook)
        )

    def remove_hooks(self) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def __del__(self) -> None:
        self.remove_hooks()

    # ── CAM generation ────────────────────────────────────────────────
    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> Tuple[np.ndarray, int, float]:
        """
        Generate Grad-CAM heatmap.

        Parameters
        ----------
        input_tensor : (1, C, H, W) tensor on the correct device.
        target_class : class index to explain; defaults to argmax.

        Returns
        -------
        cam : (H', W') float32 array in [0, 1]
        pred_class : int
        confidence : float
        """
        self.model.eval()
        inp = input_tensor.requires_grad_(True)

        out   = self.model(inp)
        probs = torch.softmax(out, dim=1)
        if target_class is None:
            target_class = int(out.argmax(dim=1).item())
        confidence = float(probs[0, target_class].item())

        self.model.zero_grad()
        one_hot = torch.zeros_like(out)
        one_hot[0, target_class] = 1.0
        out.backward(gradient=one_hot)

        # Global-average-pool the gradients → weights
        weights = self.gradients.mean(dim=[2, 3], keepdim=True)  # (1,C,1,1)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))

        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()

        return cam.squeeze().cpu().numpy(), target_class, confidence

    # ── Overlay helper ────────────────────────────────────────────────
    @staticmethod
    def overlay_on_image(
        original: np.ndarray,
        cam:      np.ndarray,
        alpha:    float = 0.4,
        colormap: int   = cv2.COLORMAP_JET,
    ) -> np.ndarray:
        h, w = original.shape[:2]
        cam_r = cv2.resize(cam, (w, h))
        heat  = cv2.applyColorMap(np.uint8(255 * cam_r), colormap)
        heat  = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
        out   = (1 - alpha) * original.astype(float) + alpha * heat.astype(float)
        return np.clip(out, 0, 255).astype(np.uint8)

    # ── Full visualisation figure ─────────────────────────────────────
    def visualize(
        self,
        input_tensor:   torch.Tensor,
        original_image: np.ndarray,
        class_names:    List[str],
        target_class:   Optional[int] = None,
        save_path:      Optional[str] = None,
    ) -> plt.Figure:
        cam, pred_cls, conf = self.generate(input_tensor, target_class)
        overlay             = self.overlay_on_image(original_image, cam)

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(original_image)
        axes[0].set_title("Original")
        axes[0].axis("off")

        im = axes[1].imshow(cam, cmap="jet", vmin=0, vmax=1)
        axes[1].set_title("Grad-CAM Heatmap")
        axes[1].axis("off")
        plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

        label = (
            class_names[pred_cls]
            if pred_cls < len(class_names)
            else str(pred_cls)
        )
        axes[2].imshow(overlay)
        axes[2].set_title(f"Overlay\n{label} ({conf:.1%})")
        axes[2].axis("off")

        plt.suptitle("Grad-CAM Explainability", fontsize=13, fontweight="bold")
        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info(f"Grad-CAM saved to {save_path}")
        return fig


# ──────────────────────────────────────────────────────────────────────────────

class GradCAMPlusPlus(GradCAM):
    """
    Grad-CAM++ uses higher-order gradients to achieve more precise
    localisation, especially when multiple instances of a class exist.
    """

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> Tuple[np.ndarray, int, float]:
        self.model.eval()
        inp = input_tensor.requires_grad_(True)

        out   = self.model(inp)
        probs = torch.softmax(out, dim=1)
        if target_class is None:
            target_class = int(out.argmax(dim=1).item())
        confidence = float(probs[0, target_class].item())

        self.model.zero_grad()
        one_hot = torch.zeros_like(out)
        one_hot[0, target_class] = 1.0
        out.backward(gradient=one_hot)

        grads = self.gradients   # (1, C, H, W)
        acts  = self.activations

        g2    = grads ** 2
        g3    = grads ** 3
        denom = 2 * g2 + acts.sum(dim=[2, 3], keepdim=True) * g3 + 1e-7
        alpha = g2 / denom
        weights = (alpha * F.relu(grads)).sum(dim=[2, 3], keepdim=True)

        cam = F.relu((weights * acts).sum(dim=1, keepdim=True))
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()

        return cam.squeeze().cpu().numpy(), target_class, confidence
