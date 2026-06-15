#!/usr/bin/env python
"""Validate processed dataset summaries and generate overlay sanity checks."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    """Parse dataset-check arguments."""
    parser = argparse.ArgumentParser(description="Check processed retinal vessel dataset summary.")
    parser.add_argument("--summary_csv", required=True, help="Path to processed dataset_summary.csv.")
    parser.add_argument("--output_dir", default="outputs", help="Output root for tables and figures.")
    parser.add_argument("--num_overlays", type=int, default=6, help="Number of overlay images to save.")
    return parser.parse_args()


def read_gray(path: str) -> np.ndarray:
    """Read a grayscale mask for validation."""
    arr = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if arr is None:
        raise FileNotFoundError(f"Could not read {path}")
    return arr


def read_color(path: str) -> np.ndarray:
    """Read a color image for validation and overlay generation."""
    arr = cv2.imread(path, cv2.IMREAD_COLOR)
    if arr is None:
        raise FileNotFoundError(f"Could not read {path}")
    return arr


def overlay(image_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Overlay vessel pixels in red for visual dataset inspection."""
    out = image_bgr.copy()
    vessel = mask > 127
    color = np.zeros_like(out)
    color[:, :, 2] = 255
    out[vessel] = cv2.addWeighted(out, 0.55, color, 0.45, 0)[vessel]
    return out


def main() -> None:
    """Validate paths, shapes, binary masks, recorded sizes, and save statistics."""
    args = parse_args()
    summary_path = Path(args.summary_csv)
    if not summary_path.exists():
        raise FileNotFoundError(f"dataset_summary.csv not found: {summary_path}")
    df = pd.read_csv(summary_path)
    required = {"image_id", "dataset", "split", "image_path", "mask_path", "fov_path", "height", "width"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{summary_path} missing columns: {sorted(missing)}")

    rows = []
    overlay_dir = Path(args.output_dir) / "figures" / "dataset_check" / summary_path.parent.name
    overlay_dir.mkdir(parents=True, exist_ok=True)

    for idx, row in df.iterrows():
        for col in ["image_path", "mask_path", "fov_path"]:
            if not Path(row[col]).exists():
                raise FileNotFoundError(f"{col} does not exist for {row['image_id']}: {row[col]}")
        image = read_color(row["image_path"])
        mask = read_gray(row["mask_path"])
        fov = read_gray(row["fov_path"])
        if image.shape[:2] != mask.shape[:2] or mask.shape[:2] != fov.shape[:2]:
            raise ValueError(f"Size mismatch for {row['image_id']}: image={image.shape[:2]}, mask={mask.shape}, fov={fov.shape}")
        values = set(np.unique(mask).tolist())
        if not values.issubset({0, 255}):
            raise ValueError(f"Mask is not binary 0/255 for {row['image_id']}: values={sorted(values)[:10]}")
        h, w = image.shape[:2]
        if int(row["height"]) != h or int(row["width"]) != w:
            raise ValueError(f"Recorded size mismatch for {row['image_id']}: csv=({row['height']}, {row['width']}), file=({h}, {w})")
        rows.append(
            {
                "image_id": row["image_id"],
                "dataset": row["dataset"],
                "split": row["split"],
                "height": h,
                "width": w,
                "vessel_pixels": int((mask > 127).sum()),
                "fov_pixels": int((fov > 127).sum()),
            }
        )
        if idx < args.num_overlays:
            cv2.imwrite(str(overlay_dir / f"{row['image_id']}_overlay.png"), overlay(image, mask))

    stats = pd.DataFrame(rows)
    table_dir = Path(args.output_dir) / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    stats_path = table_dir / f"{summary_path.parent.name}_dataset_check.csv"
    stats.to_csv(stats_path, index=False)
    print(stats.groupby("split").agg(samples=("image_id", "count"), mean_height=("height", "mean"), mean_width=("width", "mean")))
    print(f"Saved dataset check table: {stats_path}")
    print(f"Saved overlays: {overlay_dir}")


if __name__ == "__main__":
    main()
