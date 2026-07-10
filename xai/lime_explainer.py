"""
LIME (Local Interpretable Model-agnostic Explanations) for image inputs.

Reference
─────────
Ribeiro et al., "Why Should I Trust You?: Explaining the Predictions of
Any Classifier", KDD 2016.
"""

import logging
from typing import Callable, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image

logger = logging.getLogger(__name__)


class LIMEImageExplainer:
    """
    Generates superpixel-based LIME explanations for image classifiers.

    Algorithm
    ─────────
    1. Segment the image into superpixels (grid-based).
    2. Sample *num_samples* binary masks that hide random subsets.
    3. Run the model on all perturbed images.
    4. Fit a ridge regression to predict class probabilities from masks.
    5. Coefficient magnitudes give per-superpixel importance scores.
    """

    def __init__(
        self,
        model:        nn.Module,
        device:       torch.device,
        transform:    Callable,
        num_samples:  int   = 1000,
        num_segments: int   = 25,
        hide_color:   float = 0.5,
    ):
        self.model        = model
        self.device       = device
        self.transform    = transform
        self.num_samples  = num_samples
        self.num_segments = num_segments
        self.hide_color   = hide_color

    # ── Superpixel segmentation (uniform grid) ────────────────────────
    def _segment(self, image: np.ndarray) -> np.ndarray:
        h, w   = image.shape[:2]
        n_rows = int(np.ceil(np.sqrt(self.num_segments)))
        n_cols = int(np.ceil(self.num_segments / n_rows))
        seg    = np.zeros((h, w), dtype=int)
        ch, cw = h // n_rows, w // n_cols
        sid = 0
        for r in range(n_rows):
            for c in range(n_cols):
                y0, y1 = r * ch, min((r + 1) * ch, h)
                x0, x1 = c * cw, min((c + 1) * cw, w)
                seg[y0:y1, x0:x1] = sid
                sid += 1
        return seg

    # ── Perturbation ──────────────────────────────────────────────────
    def _perturb(
        self,
        image:   np.ndarray,
        seg:     np.ndarray,
        mask:    np.ndarray,
    ) -> np.ndarray:
        out = image.copy().astype(float)
        for sid, active in enumerate(mask):
            if not active:
                out[seg == sid] = self.hide_color * 255
        return out.astype(np.uint8)

    # ── Batch inference ───────────────────────────────────────────────
    def _predict_batch(self, images: List[np.ndarray]) -> np.ndarray:
        self.model.eval()
        probs_all = []
        batch_size = 32
        for i in range(0, len(images), batch_size):
            batch = images[i : i + batch_size]
            tensors = torch.stack(
                [self.transform(Image.fromarray(img)) for img in batch]
            ).to(self.device)
            with torch.no_grad():
                out = self.model(tensors)
                probs_all.extend(
                    torch.softmax(out, dim=1).cpu().numpy()
                )
        return np.array(probs_all)

    # ── Main explanation ──────────────────────────────────────────────
    def explain(
        self,
        image:         np.ndarray,
        target_class:  Optional[int] = None,
        top_k:         int = 5,
    ) -> Tuple[np.ndarray, np.ndarray, int, float]:
        """
        Returns
        -------
        importance_map : (H, W) float32 in [0, 1]
        highlighted    : (H, W, 3) uint8 — top-k segments lit, rest dimmed
        pred_class     : int
        confidence     : float
        """
        logger.info(
            f"LIME: generating explanation with {self.num_samples} samples"
        )
        seg     = self._segment(image)
        n_segs  = int(seg.max()) + 1

        # Predict on original
        orig_p  = self._predict_batch([image])[0]
        pred_class  = int(np.argmax(orig_p))
        confidence  = float(orig_p[pred_class])
        if target_class is None:
            target_class = pred_class

        # Random binary masks
        rng   = np.random.default_rng(seed=42)
        masks = rng.integers(0, 2, size=(self.num_samples, n_segs))
        masks[0] = 1   # include original

        perturbed = [self._perturb(image, seg, m) for m in masks]
        preds     = self._predict_batch(perturbed)[:, target_class]

        # Ridge regression
        try:
            from sklearn.linear_model import Ridge

            X        = masks.astype(float)
            dists    = np.sqrt(((X - X[0:1]) ** 2).sum(axis=1))
            kw       = np.sqrt(n_segs) * 0.25
            weights  = np.exp(-(dists ** 2) / (2 * kw ** 2))
            reg      = Ridge(alpha=1.0)
            reg.fit(X, preds, sample_weight=weights)
            scores   = reg.coef_
        except ImportError:
            scores = np.array(
                [
                    float(np.corrcoef(masks[:, s], preds)[0, 1] or 0)
                    for s in range(n_segs)
                ]
            )

        # Build importance map
        imap = np.zeros_like(seg, dtype=float)
        for sid, sc in enumerate(scores):
            imap[seg == sid] = sc

        lo, hi = imap.min(), imap.max()
        if hi > lo:
            imap = (imap - lo) / (hi - lo)

        # Highlight top-k positive segments
        top_ids    = np.argsort(scores)[-top_k:]
        highlight  = image.copy()
        pos_mask   = np.zeros(image.shape[:2], dtype=bool)
        for sid in top_ids:
            if scores[sid] > 0:
                pos_mask[seg == sid] = True
        highlight[~pos_mask] = (highlight[~pos_mask] * 0.3).astype(np.uint8)

        return imap, highlight, pred_class, confidence

    # ── Visualisation figure ──────────────────────────────────────────
    def visualize(
        self,
        image:        np.ndarray,
        class_names:  List[str],
        target_class: Optional[int] = None,
        save_path:    Optional[str] = None,
    ) -> plt.Figure:
        imap, highlighted, pred_cls, conf = self.explain(
            image, target_class=target_class
        )
        label = (
            class_names[pred_cls]
            if pred_cls < len(class_names)
            else str(pred_cls)
        )

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(image)
        axes[0].set_title("Original")
        axes[0].axis("off")

        im = axes[1].imshow(imap, cmap="RdYlGn", vmin=0, vmax=1)
        axes[1].set_title("LIME Feature Importance")
        axes[1].axis("off")
        plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

        axes[2].imshow(highlighted)
        axes[2].set_title(f"Top Regions\n{label} ({conf:.1%})")
        axes[2].axis("off")

        plt.suptitle("LIME Explainability", fontsize=13, fontweight="bold")
        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            logger.info(f"LIME saved to {save_path}")
        return fig
