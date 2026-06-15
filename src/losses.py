"""Loss functions for binary retinal vessel segmentation.

All trainable models return logits. Losses in this module therefore apply
sigmoid or ``binary_cross_entropy_with_logits`` internally as appropriate.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Soft Dice loss computed from logits and binary targets."""

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Return batch-averaged Dice loss without thresholding probabilities."""
        probs = torch.sigmoid(logits)
        probs = probs.reshape(probs.shape[0], -1)
        targets = targets.reshape(targets.shape[0], -1)
        intersection = (probs * targets).sum(dim=1)
        denom = probs.sum(dim=1) + targets.sum(dim=1)
        dice = (2 * intersection + self.smooth) / (denom + self.smooth)
        return 1 - dice.mean()


class BCEDiceLoss(nn.Module):
    """Weighted combination of BCEWithLogits and soft Dice loss."""

    def __init__(self, bce_weight: float = 0.5, dice_weight: float = 0.5) -> None:
        super().__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.dice = DiceLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute the configured BCE and Dice mixture from logits."""
        bce = F.binary_cross_entropy_with_logits(logits, targets)
        dice = self.dice(logits, targets)
        return self.bce_weight * bce + self.dice_weight * dice


class FocalLoss(nn.Module):
    """Binary focal loss for class-imbalanced vessel/background pixels."""

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute focal loss directly from logits and binary targets."""
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = torch.where(targets > 0.5, probs, 1 - probs)
        alpha_t = torch.where(targets > 0.5, self.alpha, 1 - self.alpha)
        loss = alpha_t * (1 - pt).pow(self.gamma) * bce
        return loss.mean()


def build_loss(name: str) -> nn.Module:
    """Create a loss module from a config string."""
    key = name.lower()
    if key in {"bce", "bcewithlogits"}:
        return nn.BCEWithLogitsLoss()
    if key == "dice":
        return DiceLoss()
    if key in {"bce_dice", "bce+dice", "bce-dice"}:
        return BCEDiceLoss()
    if key == "focal":
        return FocalLoss()
    raise ValueError(f"Unsupported loss '{name}'.")
