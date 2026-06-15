"""Device and mixed-precision selection helpers."""

from __future__ import annotations

import torch


def select_device(requested: str | None = None) -> torch.device:
    """Select CUDA, MPS, or CPU according to user request and availability."""
    choice = (requested or "auto").lower()
    if choice not in {"auto", "cuda", "mps", "cpu"}:
        raise ValueError(f"Unsupported device '{requested}'. Use auto, cuda, mps, or cpu.")

    if choice == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")
        return torch.device("cuda")

    if choice == "mps":
        if not getattr(torch.backends, "mps", None) or not torch.backends.mps.is_available():
            raise RuntimeError("MPS was requested but is not available.")
        return torch.device("mps")

    if choice == "cpu":
        return torch.device("cpu")

    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def amp_enabled(device: torch.device, requested: bool) -> bool:
    """Enable AMP only when requested and running on CUDA."""
    return bool(requested) and device.type == "cuda"
