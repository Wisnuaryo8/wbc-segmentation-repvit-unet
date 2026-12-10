"""Figures: training curves, confusion matrix and prediction grids."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from .classes import CLASS_COLORS  # noqa: E402

LINE_STYLES = ["-o", "--s", "-.^", ":v", "-d", "--P", "-.*", ":X", "-+"]


def colorize(mask: np.ndarray) -> np.ndarray:
    """HxW label map -> HxWx3 uint8 RGB. Labels without a palette entry are drawn white."""
    out = np.full((*mask.shape, 3), 255, dtype=np.uint8)
    for label, color in enumerate(CLASS_COLORS):
        out[mask == label] = color
    return out


def plot_history(history: dict, class_names: list[str], path: str | Path) -> None:
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    panels = [
        (axes[0, 0], "train_loss", "val_loss", "Loss", "Training and validation loss"),
        (axes[0, 1], "train_iou", "val_iou", "IoU (macro)", "Training and validation IoU (macro)"),
        (axes[1, 0], "train_dice", "val_dice", "Dice (macro)", "Training and validation Dice (macro)"),
    ]
    for ax, train_key, val_key, label, title in panels:
        ax.plot(epochs, history[train_key], "k-", label="Training")
        ax.plot(epochs, history[val_key], "k--", label="Validation")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.grid(True, alpha=0.4)
        ax.legend()

    ax = axes[1, 1]
    per_class = np.array(history["val_dice_per_class"]).T
    for i, values in enumerate(per_class):
        ax.plot(epochs, values, "k" + LINE_STYLES[i % len(LINE_STYLES)], markersize=3, label=class_names[i])
    ax.set_title("Validation Dice per class")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Dice")
    ax.grid(True, alpha=0.4)
    ax.legend(fontsize="x-small")

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_confusion(matrix: np.ndarray, class_names: list[str], path: str | Path) -> None:
    """Row-normalized: each row shows where the pixels of one true class ended up."""
    rows = matrix.sum(axis=1, keepdims=True)
    norm = np.divide(matrix, rows, out=np.zeros_like(matrix, dtype=np.float64), where=rows > 0)

    fig, ax = plt.subplots(figsize=(9, 8))
    image = ax.imshow(norm, cmap="Greys", vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Pixel confusion matrix (row-normalized)")
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, f"{norm[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.5 else "black")
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_predictions(
    samples: list[tuple[np.ndarray, np.ndarray | None, np.ndarray, str]],
    class_names: list[str],
    path: str | Path,
) -> None:
    """Each sample is (image in [0, 1], ground-truth labels or None, predicted labels, title)."""
    has_truth = any(truth is not None for _, truth, _, _ in samples)
    cols = 3 if has_truth else 2
    fig, axes = plt.subplots(len(samples), cols, figsize=(5 * cols, 5 * len(samples)), squeeze=False)
    for row, (image, truth, pred, title) in enumerate(samples):
        panels = [(image, title)]
        if has_truth:
            panels.append((colorize(truth) if truth is not None else np.ones_like(image), "Ground truth"))
        panels.append((colorize(pred), "Prediction"))
        for col, (picture, label) in enumerate(panels):
            axes[row, col].imshow(picture)
            axes[row, col].set_title(label)
            axes[row, col].axis("off")

    handles = [Patch(facecolor=np.array(CLASS_COLORS[i]) / 255, edgecolor="grey", label=name)
               for i, name in enumerate(class_names) if i < len(CLASS_COLORS)]
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 5), frameon=False)
    fig.tight_layout(rect=(0, 0.04 if len(samples) > 1 else 0.1, 1, 1))
    fig.savefig(path, dpi=100)
    plt.close(fig)
