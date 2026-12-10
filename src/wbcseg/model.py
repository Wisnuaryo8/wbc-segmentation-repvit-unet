"""U-Net with a timm backbone, built through Wisnuaryo8/pretrained-backbones-unet."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn


def build_model(backbone: str, num_classes: int, in_channels: int = 3, pretrained: bool = True) -> nn.Module:
    """The thesis model. The network returns raw logits of shape (N, num_classes, H, W).

    The thesis notebooks also passed activation="softmax"; that library only uses the argument in
    the optional center block, which is disabled, so it never changed the output and is left out.
    """
    from backbones_unet.model.unet import Unet

    return Unet(backbone=backbone, in_channels=in_channels, num_classes=num_classes, pretrained=pretrained)


def unwrap(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.DataParallel) else model


def save_weights(model: nn.Module, path: str | Path) -> None:
    """Save a plain state_dict, the same format as the thesis checkpoint."""
    torch.save(unwrap(model).state_dict(), path)


def load_weights(model: nn.Module, path: str | Path, device: torch.device | str = "cpu") -> nn.Module:
    """Load a state_dict saved by this repo or by the thesis notebooks (with or without DataParallel)."""
    state = torch.load(path, map_location=device, weights_only=True)
    if isinstance(state, dict) and "model" in state and isinstance(state["model"], dict):
        state = state["model"]
    state = {key.removeprefix("module."): value for key, value in state.items()}
    unwrap(model).load_state_dict(state)
    return model


def load_model(config: dict, checkpoint: str | Path, device: torch.device) -> nn.Module:
    """Build the model from `config["model"]` without downloading encoder weights, then load `checkpoint`."""
    m = config["model"]
    model = build_model(m["backbone"], m["num_classes"], m.get("in_channels", 3), pretrained=False)
    load_weights(model, checkpoint, device)
    return model.to(device).eval()
