"""Synchronized image, vessel-mask, and FOV-mask transforms."""

from __future__ import annotations

import cv2
import numpy as np


def _rotate90(image: np.ndarray, mask: np.ndarray, fov: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotate image, mask, and FOV by the same multiple of 90 degrees."""
    return np.rot90(image, k).copy(), np.rot90(mask, k).copy(), np.rot90(fov, k).copy()


def apply_train_augmentations(
    image: np.ndarray,
    mask: np.ndarray,
    fov: np.ndarray,
    config: dict | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply training-time augmentation while preserving label alignment."""
    cfg = config or {}
    if not cfg.get("enabled", False):
        return image, mask, fov

    if cfg.get("horizontal_flip", True) and np.random.rand() < 0.5:
        image = np.flip(image, axis=1).copy()
        mask = np.flip(mask, axis=1).copy()
        fov = np.flip(fov, axis=1).copy()

    if cfg.get("vertical_flip", True) and np.random.rand() < 0.5:
        image = np.flip(image, axis=0).copy()
        mask = np.flip(mask, axis=0).copy()
        fov = np.flip(fov, axis=0).copy()

    if cfg.get("rotate90", True):
        k = int(np.random.randint(0, 4))
        if k:
            image, mask, fov = _rotate90(image, mask, fov, k)

    if cfg.get("brightness_contrast", True):
        alpha = float(np.random.uniform(0.9, 1.1))
        beta = float(np.random.uniform(-0.05, 0.05))
        image = np.clip(image * alpha + beta, 0.0, 1.0)

    if cfg.get("gaussian_noise", False) and np.random.rand() < 0.5:
        sigma = float(cfg.get("noise_std", 0.02))
        image = np.clip(image + np.random.normal(0, sigma, size=image.shape), 0.0, 1.0)

    return image.astype(np.float32), mask.astype(np.float32), fov.astype(np.float32)


def resize_sample(
    image: np.ndarray,
    mask: np.ndarray,
    fov: np.ndarray,
    input_size: int | list[int] | tuple[int, int] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resize sample arrays using interpolation appropriate for image and masks."""
    if input_size is None:
        return image, mask, fov
    if isinstance(input_size, int):
        height, width = input_size, input_size
    else:
        height, width = int(input_size[0]), int(input_size[1])
    image_r = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    mask_r = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    fov_r = cv2.resize(fov, (width, height), interpolation=cv2.INTER_NEAREST)
    return image_r, (mask_r > 0.5).astype(np.float32), (fov_r > 0.5).astype(np.float32)
