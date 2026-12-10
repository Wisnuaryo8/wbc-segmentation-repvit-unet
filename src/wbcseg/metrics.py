"""Pixel-level segmentation metrics from an accumulated confusion matrix.

Macro averages skip classes that appear in neither the target nor the prediction, which matches
torchmetrics' multiclass JaccardIndex / F1Score with average="macro" (the metrics used during the
thesis training run). Dice equals the pixel-level F1 score.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


class ConfusionMatrix:
    """Rows are true classes, columns are predicted classes."""

    def __init__(self, num_classes: int, device: torch.device | str = "cpu"):
        self.num_classes = num_classes
        self.matrix = torch.zeros(num_classes, num_classes, dtype=torch.int64, device=device)

    def reset(self) -> None:
        self.matrix.zero_()

    @torch.no_grad()
    def update(self, logits_or_labels: torch.Tensor, target: torch.Tensor) -> None:
        """Accepts logits (N, C, H, W) or predicted labels (N, H, W)."""
        pred = logits_or_labels.argmax(dim=1) if logits_or_labels.ndim == target.ndim + 1 else logits_or_labels
        pred = pred.reshape(-1).to(self.matrix.device, torch.int64)
        true = target.reshape(-1).to(self.matrix.device, torch.int64)
        valid = (true >= 0) & (true < self.num_classes)
        index = true[valid] * self.num_classes + pred[valid]
        self.matrix += torch.bincount(index, minlength=self.num_classes**2).reshape(self.num_classes, self.num_classes)

    def compute(self) -> "Scores":
        return Scores.from_matrix(self.matrix.cpu().numpy())


@dataclass
class Scores:
    matrix: np.ndarray
    iou: np.ndarray
    dice: np.ndarray
    precision: np.ndarray
    recall: np.ndarray
    support: np.ndarray
    present: np.ndarray
    pixel_accuracy: float

    @classmethod
    def from_matrix(cls, matrix: np.ndarray) -> "Scores":
        matrix = matrix.astype(np.float64)
        tp = np.diag(matrix)
        fp = matrix.sum(axis=0) - tp
        fn = matrix.sum(axis=1) - tp
        total = matrix.sum()
        return cls(
            matrix=matrix.astype(np.int64),
            iou=_divide(tp, tp + fp + fn),
            dice=_divide(2 * tp, 2 * tp + fp + fn),
            precision=_divide(tp, tp + fp),
            recall=_divide(tp, tp + fn),
            support=matrix.sum(axis=1).astype(np.int64),
            present=(tp + fp + fn) > 0,
            pixel_accuracy=float(tp.sum() / total) if total else 0.0,
        )

    def macro(self, values: np.ndarray) -> float:
        return float(values[self.present].mean()) if self.present.any() else 0.0

    @property
    def mean_iou(self) -> float:
        return self.macro(self.iou)

    @property
    def mean_dice(self) -> float:
        return self.macro(self.dice)

    def to_dict(self, class_names: list[str]) -> dict:
        return {
            "pixel_accuracy": self.pixel_accuracy,
            "mean_iou": self.mean_iou,
            "mean_dice": self.mean_dice,
            "mean_precision": self.macro(self.precision),
            "mean_recall": self.macro(self.recall),
            "per_class": {
                name: {
                    "iou": float(self.iou[i]),
                    "dice": float(self.dice[i]),
                    "precision": float(self.precision[i]),
                    "recall": float(self.recall[i]),
                    "support_pixels": int(self.support[i]),
                }
                for i, name in enumerate(class_names)
            },
            "confusion_matrix": self.matrix.tolist(),
        }

    def to_markdown(self, class_names: list[str]) -> str:
        lines = [
            "| Class | Dice | IoU | Precision | Recall | Pixels |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for i, name in enumerate(class_names):
            lines.append(
                f"| {name} | {self.dice[i]:.4f} | {self.iou[i]:.4f} | {self.precision[i]:.4f} "
                f"| {self.recall[i]:.4f} | {self.support[i]:,} |"
            )
        lines.append(
            f"| **Macro average** | **{self.mean_dice:.4f}** | **{self.mean_iou:.4f}** "
            f"| **{self.macro(self.precision):.4f}** | **{self.macro(self.recall):.4f}** | |"
        )
        lines.append("")
        lines.append(f"Pixel accuracy: {self.pixel_accuracy:.4f}")
        return "\n".join(lines) + "\n"


def _divide(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    out = np.zeros_like(num, dtype=np.float64)
    np.divide(num, den, out=out, where=den > 0)
    return out
