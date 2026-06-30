"""
Comprehensive evaluation utilities:
  - Accuracy, precision, recall, F1, ROC-AUC
  - Confusion matrix, ROC curve, training-history plots
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")          # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader
from tqdm import tqdm

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """Run inference and compute / visualise evaluation metrics."""

    def __init__(
        self,
        model:       nn.Module,
        device:      torch.device,
        class_names: List[str],
    ):
        self.model       = model
        self.device      = device
        self.class_names = class_names

    # ── Inference ─────────────────────────────────────────────────────
    @torch.no_grad()
    def predict(
        self, loader: DataLoader
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Returns
        -------
        true_labels, pred_labels, pred_probs  (all np.ndarray)
        """
        self.model.eval()
        all_labels, all_preds, all_probs = [], [], []

        for images, labels in tqdm(loader, desc="Evaluating"):
            images = images.to(self.device)
            out    = self.model(images)
            probs  = torch.softmax(out, dim=1)
            preds  = out.argmax(dim=1)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

        return (
            np.array(all_labels),
            np.array(all_preds),
            np.array(all_probs),
        )

    # ── Metric computation ────────────────────────────────────────────
    def compute_metrics(
        self,
        true_labels: np.ndarray,
        pred_labels: np.ndarray,
        pred_probs:  np.ndarray,
    ) -> Dict:
        accuracy = float((true_labels == pred_labels).mean())
        report   = classification_report(
            true_labels, pred_labels,
            target_names=self.class_names, output_dict=True,
            zero_division=0,
        )
        metrics: Dict = {
            "accuracy":              accuracy,
            "precision":             report["weighted avg"]["precision"],
            "recall":                report["weighted avg"]["recall"],
            "f1_score":              report["weighted avg"]["f1-score"],
            "classification_report": report,
        }

        if len(self.class_names) == 2:
            try:
                metrics["roc_auc"] = float(
                    roc_auc_score(true_labels, pred_probs[:, 1])
                )
                metrics["average_precision"] = float(
                    average_precision_score(true_labels, pred_probs[:, 1])
                )
            except Exception as exc:
                logger.warning(f"AUC computation skipped: {exc}")

        return metrics

    # ── Plots ─────────────────────────────────────────────────────────
    def plot_confusion_matrix(
        self,
        true_labels: np.ndarray,
        pred_labels: np.ndarray,
        save_path:   Optional[str] = None,
        normalize:   bool = True,
    ) -> plt.Figure:
        cm = confusion_matrix(true_labels, pred_labels)
        if normalize:
            cm_disp = cm.astype(float) / cm.sum(axis=1, keepdims=True)
            fmt = ".2f"
            title = "Normalised Confusion Matrix"
        else:
            cm_disp = cm
            fmt = "d"
            title = "Confusion Matrix"

        fig, ax = plt.subplots(figsize=(7, 6))
        sns.heatmap(
            cm_disp, annot=True, fmt=fmt, cmap="Blues",
            xticklabels=self.class_names,
            yticklabels=self.class_names, ax=ax,
        )
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_ylabel("True Label")
        ax.set_xlabel("Predicted Label")
        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        return fig

    def plot_roc_curve(
        self,
        true_labels: np.ndarray,
        pred_probs:  np.ndarray,
        save_path:   Optional[str] = None,
    ) -> Optional[plt.Figure]:
        if len(self.class_names) != 2:
            return None

        fpr, tpr, _ = roc_curve(true_labels, pred_probs[:, 1])
        auc         = roc_auc_score(true_labels, pred_probs[:, 1])

        fig, ax = plt.subplots(figsize=(7, 6))
        ax.plot(fpr, tpr, color="darkorange", lw=2,
                label=f"ROC (AUC = {auc:.3f})")
        ax.plot([0, 1], [0, 1], "navy", lw=2, linestyle="--",
                label="Random")
        ax.set(xlim=[0, 1], ylim=[0, 1.05],
               xlabel="False Positive Rate",
               ylabel="True Positive Rate",
               title="ROC Curve")
        ax.legend(loc="lower right")
        ax.grid(alpha=0.3)
        plt.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        return fig

    def plot_training_history(
        self,
        history:  Dict,
        save_dir: Optional[str] = None,
    ) -> plt.Figure:
        epochs = range(1, len(history["train_loss"]) + 1)
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))

        axes[0].plot(epochs, history["train_loss"], "b-o",
                     label="Train", markersize=4)
        axes[0].plot(epochs, history["val_loss"], "r-o",
                     label="Val", markersize=4)
        axes[0].set(title="Loss", xlabel="Epoch", ylabel="Loss")
        axes[0].legend()
        axes[0].grid(alpha=0.3)

        axes[1].plot(epochs, history["train_acc"], "b-o",
                     label="Train", markersize=4)
        axes[1].plot(epochs, history["val_acc"], "r-o",
                     label="Val", markersize=4)
        axes[1].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy")
        axes[1].legend()
        axes[1].grid(alpha=0.3)

        plt.suptitle("Training History", fontsize=14, fontweight="bold")
        plt.tight_layout()

        if save_dir:
            fig.savefig(
                str(Path(save_dir) / "training_history.png"),
                dpi=150, bbox_inches="tight",
            )
        return fig

    # ── Full evaluation pipeline ──────────────────────────────────────
    def full_evaluation(
        self,
        test_loader: DataLoader,
        save_dir:    Optional[str] = None,
    ) -> Dict:
        logger.info("Running full evaluation...")
        true_labels, pred_labels, pred_probs = self.predict(test_loader)
        metrics = self.compute_metrics(true_labels, pred_labels, pred_probs)

        logger.info(f"  Accuracy : {metrics['accuracy']:.4f}")
        logger.info(f"  F1 Score : {metrics['f1_score']:.4f}")
        if "roc_auc" in metrics:
            logger.info(f"  ROC-AUC  : {metrics['roc_auc']:.4f}")

        if save_dir:
            out = Path(save_dir)
            out.mkdir(parents=True, exist_ok=True)

            # JSON
            serialisable = {
                k: v for k, v in metrics.items()
                if k != "classification_report"
            }
            serialisable["classification_report"] = metrics.get(
                "classification_report", {}
            )
            with open(out / "metrics.json", "w") as f:
                json.dump(serialisable, f, indent=2)

            # Plots
            self.plot_confusion_matrix(
                true_labels, pred_labels,
                save_path=str(out / "confusion_matrix.png"),
            )
            plt.close()

            if len(self.class_names) == 2:
                self.plot_roc_curve(
                    true_labels, pred_probs,
                    save_path=str(out / "roc_curve.png"),
                )
                plt.close()

            logger.info(f"Evaluation artefacts saved to {save_dir}")

        return metrics
