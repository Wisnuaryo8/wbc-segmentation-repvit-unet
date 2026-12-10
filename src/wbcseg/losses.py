"""Training loss: weighted sum of multi-class Dice loss and cross-entropy."""

from __future__ import annotations

import torch
from torch import nn


class ComboLoss(nn.Module):
    """loss = dice_weight * Dice(logits, target) + ce_weight * CrossEntropy(logits, target)."""

    def __init__(self, dice_weight: float = 0.5, ce_weight: float = 0.5, class_weights: torch.Tensor | None = None):
        super().__init__()
        from segmentation_models_pytorch.losses import DiceLoss

        self.dice = DiceLoss(mode="multiclass", from_logits=True)
        self.ce = nn.CrossEntropyLoss(weight=class_weights)
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.dice_weight * self.dice(logits, target) + self.ce_weight * self.ce(logits, target)
