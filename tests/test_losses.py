"""Smoke tests for all configured loss functions."""

import pytest
import torch

from src.losses import build_loss


@pytest.mark.parametrize("name", ["bce", "dice", "bce_dice", "focal"])
def test_losses_forward_backward(name):
    """Each loss must produce finite values and backpropagate into logits."""
    logits = torch.randn(2, 1, 16, 16, requires_grad=True)
    targets = (torch.rand(2, 1, 16, 16) > 0.7).float()
    loss_fn = build_loss(name)
    loss = loss_fn(logits, targets)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
