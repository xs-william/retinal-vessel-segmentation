"""Optional post-processing for binary vessel masks."""

from __future__ import annotations

import cv2
import numpy as np
from skimage import morphology


def apply_postprocess(binary: np.ndarray, config: dict | None = None) -> np.ndarray:
    """Apply explicitly configured component filtering and morphology operations."""
    cfg = config or {}
    if not cfg.get("enabled", False):
        return (binary > 0.5).astype(np.float32)

    out = binary > 0.5
    min_size = int(cfg.get("remove_small_components", 0) or 0)
    if min_size > 0:
        out = morphology.remove_small_objects(out, min_size=min_size)

    op = str(cfg.get("morphology", "none")).lower()
    kernel_size = int(cfg.get("kernel_size", 3))
    if op != "none":
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        arr = out.astype(np.uint8) * 255
        if op == "open":
            arr = cv2.morphologyEx(arr, cv2.MORPH_OPEN, kernel)
        elif op == "close":
            arr = cv2.morphologyEx(arr, cv2.MORPH_CLOSE, kernel)
        elif op == "open_close":
            arr = cv2.morphologyEx(arr, cv2.MORPH_OPEN, kernel)
            arr = cv2.morphologyEx(arr, cv2.MORPH_CLOSE, kernel)
        else:
            raise ValueError(f"Unsupported morphology postprocess '{op}'.")
        out = arr > 127
    return out.astype(np.float32)
