"""Dataset and image preprocessing utilities for retinal vessel segmentation.

This module converts rows from ``dataset_summary.csv`` into PyTorch tensors while
keeping image, vessel mask, and FOV mask transformations aligned.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .transforms import apply_train_augmentations, resize_sample


def _read_rgb(path: str | Path) -> np.ndarray:
    """Read an image from disk and return RGB channel order."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _read_gray(path: str | Path) -> np.ndarray:
    """Read a single-channel mask image from disk."""
    arr = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if arr is None:
        raise FileNotFoundError(f"Could not read mask: {path}")
    return arr


def _clahe_uint8(gray: np.ndarray) -> np.ndarray:
    """Apply CLAHE contrast enhancement to an 8-bit grayscale image."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray.astype(np.uint8))


def preprocess_image(rgb: np.ndarray, input_mode: str = "rgb") -> np.ndarray:
    """Convert an RGB fundus image into the configured model input tensor layout.

    Supported modes are RGB, green channel, and green channel with CLAHE. The
    returned array is normalized to [0, 1] and keeps channel-last layout.
    """
    mode = input_mode.lower()
    if mode == "rgb":
        return rgb.astype(np.float32) / 255.0
    green = rgb[:, :, 1]
    if mode == "green":
        return (green.astype(np.float32) / 255.0)[:, :, None]
    if mode == "green_clahe":
        return (_clahe_uint8(green).astype(np.float32) / 255.0)[:, :, None]
    raise ValueError(f"Unsupported input_mode '{input_mode}'. Use rgb, green, or green_clahe.")


class RetinalVesselDataset(Dataset):
    """PyTorch Dataset backed by a processed retinal-vessel summary CSV.

    Each sample contains image, vessel mask, FOV mask, image id, and metadata.
    The dataset only reads the requested split and does not perform any
    train/validation/test decision internally, which avoids test-set leakage.
    """

    def __init__(
        self,
        summary_csv: str | Path,
        split: str,
        input_size: int | list[int] | tuple[int, int] | None = None,
        input_mode: str = "rgb",
        augmentation: dict[str, Any] | None = None,
        training: bool = False,
        use_fov_mask: bool = True,
    ) -> None:
        self.summary_csv = Path(summary_csv)
        if not self.summary_csv.exists():
            raise FileNotFoundError(f"Dataset summary not found: {self.summary_csv}")
        df = pd.read_csv(self.summary_csv)
        if "split" not in df.columns:
            raise ValueError(f"{summary_csv} must contain a 'split' column.")
        self.df = df[df["split"].astype(str) == str(split)].reset_index(drop=True)
        if self.df.empty:
            raise ValueError(f"No samples with split='{split}' in {summary_csv}.")
        self.split = split
        self.input_size = input_size
        self.input_mode = input_mode
        self.augmentation = augmentation or {}
        self.training = training
        self.use_fov_mask = use_fov_mask

    def __len__(self) -> int:
        """Return the number of samples in the selected split."""
        return len(self.df)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Load one sample and return tensors in channel-first PyTorch format."""
        row = self.df.iloc[index]
        rgb = _read_rgb(row["image_path"])
        mask = (_read_gray(row["mask_path"]) > 127).astype(np.float32)
        fov_path = row.get("fov_path", "")
        if self.use_fov_mask and isinstance(fov_path, str) and fov_path and Path(fov_path).exists():
            fov = (_read_gray(fov_path) > 127).astype(np.float32)
        else:
            fov = np.ones(mask.shape, dtype=np.float32)

        image = preprocess_image(rgb, self.input_mode)
        image, mask, fov = resize_sample(image, mask, fov, self.input_size)
        if self.training:
            image, mask, fov = apply_train_augmentations(image, mask, fov, self.augmentation)

        if image.ndim == 2:
            image = image[:, :, None]
        image_t = torch.from_numpy(np.transpose(image.astype(np.float32), (2, 0, 1)))
        mask_t = torch.from_numpy(mask.astype(np.float32)[None, :, :])
        fov_t = torch.from_numpy(fov.astype(np.float32)[None, :, :])
        return {
            "image": image_t,
            "mask": mask_t,
            "fov": fov_t,
            "image_id": str(row["image_id"]),
            "dataset": str(row.get("dataset", "")),
            "image_path": str(row["image_path"]),
            "mask_path": str(row["mask_path"]),
            "fov_path": str(row.get("fov_path", "")),
            "original_size": (int(row.get("height", mask.shape[0])), int(row.get("width", mask.shape[1]))),
        }
