"""Smoke tests for the processed-summary-backed Dataset."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.datasets import RetinalVesselDataset


def test_dataset_reads_summary_and_shapes(tmp_path: Path):
    """Dataset should read CSV paths and return resized tensors with expected shapes."""
    image = np.zeros((12, 10, 3), dtype=np.uint8)
    image[:, :, 1] = 120
    mask = np.zeros((12, 10), dtype=np.uint8)
    mask[2:5, 3:7] = 255
    fov = np.ones((12, 10), dtype=np.uint8) * 255
    image_path = tmp_path / "image.png"
    mask_path = tmp_path / "mask.png"
    fov_path = tmp_path / "fov.png"
    cv2.imwrite(str(image_path), image)
    cv2.imwrite(str(mask_path), mask)
    cv2.imwrite(str(fov_path), fov)
    summary = tmp_path / "dataset_summary.csv"
    pd.DataFrame(
        [
            {
                "image_id": "toy",
                "dataset": "toy",
                "split": "train",
                "image_path": image_path.as_posix(),
                "mask_path": mask_path.as_posix(),
                "fov_path": fov_path.as_posix(),
                "height": 12,
                "width": 10,
            }
        ]
    ).to_csv(summary, index=False)
    dataset = RetinalVesselDataset(summary, split="train", input_size=16, input_mode="green_clahe")
    item = dataset[0]
    assert item["image"].shape == (1, 16, 16)
    assert item["mask"].shape == (1, 16, 16)
    assert item["fov"].shape == (1, 16, 16)
    assert item["image_id"] == "toy"
