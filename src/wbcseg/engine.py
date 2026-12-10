"""One pass over a data loader, for training or evaluation."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .metrics import ConfusionMatrix, Scores


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    num_classes: int,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    desc: str = "",
) -> tuple[float, Scores]:
    """Train when `optimizer` is given, otherwise evaluate. Returns (mean loss per image, scores).

    Batches whose loss is NaN or infinite are skipped, as in the thesis run.
    """
    training = optimizer is not None
    model.train(training)
    confusion = ConfusionMatrix(num_classes, device)
    amp = scaler is not None and scaler.is_enabled()
    total_loss, seen = 0.0, 0

    with torch.set_grad_enabled(training):
        for images, masks in tqdm(loader, desc=desc, leave=False):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(images)
                loss = criterion(logits, masks)
            if not math.isfinite(loss.item()):
                continue
            if training:
                optimizer.zero_grad(set_to_none=True)
                if amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            total_loss += loss.item() * images.size(0)
            seen += images.size(0)
            confusion.update(logits.detach(), masks)

    return (total_loss / seen if seen else float("nan")), confusion.compute()


@torch.no_grad()
def predict_labels(model: nn.Module, images: torch.Tensor) -> torch.Tensor:
    """(N, 3, H, W) normalized images -> (N, H, W) predicted labels on the same device."""
    model.eval()
    return model(images).argmax(dim=1)
