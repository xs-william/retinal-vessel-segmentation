"""Model registry for trainable retinal vessel segmentation networks."""

from __future__ import annotations

from .attention_unet import AttentionUNet
from .unet import UNet


def build_model(name: str, in_channels: int, out_channels: int = 1, base_channels: int = 32):
    """Instantiate a trainable model by config name."""
    key = name.lower()
    if key == "unet":
        return UNet(in_channels=in_channels, out_channels=out_channels, base_channels=base_channels)
    if key in {"attention_unet", "attention-unet", "att_unet"}:
        return AttentionUNet(in_channels=in_channels, out_channels=out_channels, base_channels=base_channels)
    raise ValueError(f"Unsupported trainable model '{name}'.")


__all__ = ["UNet", "AttentionUNet", "build_model"]
