"""Visualization utilities for masks, overlays, curves, and panels."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from .io import ensure_dir


def to_uint8_image(image: np.ndarray) -> np.ndarray:
    """Convert channel-first/channel-last image arrays to uint8 image format."""
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[0] in {1, 3}:
        arr = np.transpose(arr, (1, 2, 0))
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    arr = arr.astype(np.float32)
    if arr.max() <= 1.0:
        arr = arr * 255.0
    return np.clip(arr, 0, 255).astype(np.uint8)


def mask_to_uint8(mask: np.ndarray) -> np.ndarray:
    """Convert a binary mask-like array to 0/255 uint8 format."""
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = np.squeeze(arr)
    return (arr > 0.5).astype(np.uint8) * 255


def save_image(path: str | Path, image: np.ndarray) -> None:
    """Save an RGB or grayscale NumPy image to disk."""
    path = Path(path)
    ensure_dir(path.parent)
    arr = to_uint8_image(image)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), arr)


def overlay_mask(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int] = (255, 0, 0), alpha: float = 0.4) -> np.ndarray:
    """Overlay a binary vessel mask on an RGB image."""
    img = to_uint8_image(image)
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    m = mask_to_uint8(mask) > 0
    overlay = img.copy()
    overlay[m] = color
    return cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)


def error_map(pred: np.ndarray, target: np.ndarray, fov: np.ndarray | None = None) -> np.ndarray:
    """Create an RGB error map for TP, FP, and FN pixels inside the FOV."""
    pred_b = np.asarray(pred) > 0.5
    target_b = np.asarray(target) > 0.5
    if fov is None:
        region = np.ones_like(target_b, dtype=bool)
    else:
        region = np.asarray(fov) > 0.5
    canvas = np.zeros((*target_b.shape[-2:], 3), dtype=np.uint8)
    pred_b = np.squeeze(pred_b)
    target_b = np.squeeze(target_b)
    region = np.squeeze(region)
    tp = pred_b & target_b & region
    fp = pred_b & ~target_b & region
    fn = ~pred_b & target_b & region
    canvas[tp] = (0, 200, 0)
    canvas[fp] = (220, 40, 40)
    canvas[fn] = (40, 120, 255)
    return canvas


def save_training_curve(log_csv: str | Path, out_path: str | Path) -> None:
    """Plot training loss, validation loss, and validation Dice from a CSV log."""
    import pandas as pd

    df = pd.read_csv(log_csv)
    if df.empty:
        return
    ensure_dir(Path(out_path).parent)
    plt.figure(figsize=(7, 4))
    if "train_loss" in df:
        plt.plot(df["epoch"], df["train_loss"], label="train loss")
    if "val_loss" in df:
        plt.plot(df["epoch"], df["val_loss"], label="val loss")
    if "val_dice" in df:
        plt.plot(df["epoch"], df["val_dice"], label="val Dice")
    plt.xlabel("Epoch")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def save_qualitative_panel(records: list[dict], out_path: str | Path, max_rows: int = 4) -> None:
    """Save a multi-row panel of image, ground truth, prediction, and error maps."""
    if not records:
        return
    records = records[:max_rows]
    headers = ["Image", "GT", "Prediction", "Error"]
    fig, axes = plt.subplots(len(records), 4, figsize=(12, 3 * len(records)))
    if len(records) == 1:
        axes = np.expand_dims(axes, axis=0)
    for row_idx, rec in enumerate(records):
        images = [rec["image"], rec["gt"], rec["pred"], rec["error"]]
        for col_idx, arr in enumerate(images):
            ax = axes[row_idx, col_idx]
            ax.imshow(arr, cmap="gray" if col_idx in {1, 2} else None)
            if row_idx == 0:
                ax.set_title(headers[col_idx])
            ax.axis("off")
    ensure_dir(Path(out_path).parent)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
