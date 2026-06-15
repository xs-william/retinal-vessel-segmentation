"""Classical image-processing baseline for retinal vessel extraction."""

from __future__ import annotations

import cv2
import numpy as np
from skimage import filters, morphology


def _normalize01(arr: np.ndarray) -> np.ndarray:
    """Normalize an array to [0, 1], guarding against constant inputs."""
    arr = arr.astype(np.float32)
    mn, mx = float(arr.min()), float(arr.max())
    if mx - mn < 1e-7:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr - mn) / (mx - mn)


def green_channel_clahe(image: np.ndarray) -> np.ndarray:
    """Extract the green channel and enhance local contrast with CLAHE."""
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[0] in {1, 3}:
        arr = np.transpose(arr, (1, 2, 0))
    if arr.ndim == 3:
        green = arr[:, :, 1]
    else:
        green = arr
    if green.max() <= 1.0:
        green = green * 255.0
    green = np.clip(green, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(green)


def vessel_probability(image: np.ndarray, enhancement: str = "frangi") -> np.ndarray:
    """Generate a probability-like vessel response map with a classical filter."""
    green = green_channel_clahe(image)
    gray = green.astype(np.float32) / 255.0
    method = enhancement.lower()
    if method == "frangi":
        try:
            response = filters.frangi(gray, sigmas=range(1, 5), black_ridges=True)
        except TypeError:
            response = filters.frangi(gray, scale_range=(1, 4), scale_step=1, black_ridges=True)
    elif method == "blackhat":
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        response = cv2.morphologyEx(green, cv2.MORPH_BLACKHAT, kernel).astype(np.float32)
    else:
        raise ValueError(f"Unsupported classical enhancement '{enhancement}'.")
    return _normalize01(response)


def threshold_probability(probability: np.ndarray, threshold: float | None = None, min_size: int = 0) -> np.ndarray:
    """Threshold a vessel response map and optionally remove small components."""
    prob = _normalize01(probability)
    if threshold is None:
        try:
            threshold = float(filters.threshold_otsu(prob))
        except ValueError:
            threshold = 0.5
    binary = prob >= threshold
    if min_size > 0:
        binary = morphology.remove_small_objects(binary, min_size=int(min_size))
    return binary.astype(np.float32)


def classical_predict(image: np.ndarray, config: dict | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Run the full classical baseline and return probability and binary maps."""
    cfg = config or {}
    prob = vessel_probability(image, enhancement=cfg.get("enhancement", "frangi"))
    binary = threshold_probability(prob, threshold=cfg.get("threshold"), min_size=int(cfg.get("remove_small_objects", 0)))
    return prob.astype(np.float32), binary.astype(np.float32)
