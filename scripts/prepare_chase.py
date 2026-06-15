#!/usr/bin/env python
"""Prepare CHASE_DB1 raw files into the unified processed dataset layout.

Observer1 annotations are used as the primary vessel ground truth.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def parse_args() -> argparse.Namespace:
    """Parse CHASE_DB1 preprocessing arguments."""
    parser = argparse.ArgumentParser(description="Prepare CHASE_DB1 into a unified processed layout.")
    parser.add_argument("--raw_dir", required=True, help="Raw CHASE_DB1 directory.")
    parser.add_argument("--out_dir", required=True, help="Processed output directory.")
    parser.add_argument("--trainval_count", type=int, default=20, help="First N images used for train/val.")
    parser.add_argument("--val_count", type=int, default=4, help="Validation images from the train/val portion.")
    return parser.parse_args()


def image_key(path: Path) -> str:
    """Return a normalized CHASE image key used for matching observer masks."""
    match = re.search(r"(Image[_-]?\d+[LR]?)", path.stem, flags=re.IGNORECASE)
    if match:
        return match.group(1).replace("-", "_").lower()
    return path.stem.lower()


def numeric_key(path: Path) -> int:
    """Extract the numeric image order for deterministic splitting."""
    key = image_key(path)
    match = re.search(r"(\d+)", key)
    return int(match.group(1)) if match else 9999


def sort_key(path: Path) -> tuple[int, str]:
    """Sort CHASE files by numeric id and normalized key."""
    return numeric_key(path), image_key(path)


def candidate_images(raw_dir: Path) -> list[Path]:
    """Find fundus images while excluding labels, masks, and segmentation files."""
    files = [p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    excluded = ("1stho", "2ndho", "manual", "mask", "label", "seg")
    return sorted([p for p in files if not any(x in p.stem.lower() for x in excluded)], key=sort_key)


def candidate_masks(raw_dir: Path, observer: int = 1) -> list[Path]:
    """Find observer-specific manual masks from common CHASE file names."""
    files = [p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    if observer == 1:
        patterns = ("1stho", "1st", "observer1", "manual1")
        reject = ("2ndho", "2nd", "observer2", "manual2")
    else:
        patterns = ("2ndho", "2nd", "observer2", "manual2")
        reject = ("1stho", "1st", "observer1", "manual1")
    out = []
    for p in files:
        stem = p.stem.lower()
        if any(r in stem for r in reject):
            continue
        if any(pattern in stem for pattern in patterns):
            out.append(p)
    return sorted(out, key=sort_key)


def find_mask(masks: list[Path], key: str) -> Path:
    """Locate the observer1 mask corresponding to a normalized image key."""
    matches = [p for p in masks if image_key(p) == key or key in p.stem.lower()]
    if not matches:
        raise FileNotFoundError(
            f"Could not find observer1 mask for CHASE_DB1 image key '{key}'. "
            "Expected names like Image_01L_1stHO.png."
        )
    return matches[0]


def read_image(path: Path, grayscale: bool = False) -> np.ndarray:
    """Read a CHASE image or mask with OpenCV."""
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    arr = cv2.imread(str(path), flag)
    if arr is None:
        raise FileNotFoundError(f"Could not read {path}")
    return arr


def write_png(path: Path, arr: np.ndarray) -> None:
    """Write a processed CHASE image, vessel mask, or FOV mask."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), arr)


def process_record(split: str, image_path: Path, mask_path: Path, out_dir: Path, fov_path: Path | None = None, image_id: str | None = None) -> dict:
    """Convert one CHASE sample into processed files and a summary row."""
    key = image_key(image_path)
    image_id = image_id or f"CHASE_DB1_{key}"
    image = read_image(image_path, grayscale=False)
    mask = (read_image(mask_path, grayscale=True) > 127).astype(np.uint8) * 255
    if image.shape[:2] != mask.shape[:2]:
        raise ValueError(f"Image/mask size mismatch for {image_path.name}: {image.shape[:2]} vs {mask.shape[:2]}")
    if fov_path is not None and fov_path.exists():
        fov = (read_image(fov_path, grayscale=True) > 127).astype(np.uint8) * 255
    else:
        fov = np.ones(mask.shape, dtype=np.uint8) * 255
    h, w = image.shape[:2]
    image_out = out_dir / "images" / split / f"{image_id}.png"
    mask_out = out_dir / "masks" / split / f"{image_id}.png"
    fov_out = out_dir / "fov_masks" / split / f"{image_id}.png"
    write_png(image_out, image)
    write_png(mask_out, mask)
    write_png(fov_out, fov)
    return {
        "image_id": image_id,
        "dataset": "CHASE_DB1",
        "split": split,
        "image_path": image_out.as_posix(),
        "mask_path": mask_out.as_posix(),
        "fov_path": fov_out.as_posix(),
        "height": h,
        "width": w,
    }


def split_layout_dirs(raw_dir: Path) -> tuple[Path, Path] | None:
    """Detect Kaggle-style train/test folder layout if present."""
    training_candidates = [p for p in raw_dir.rglob("images") if "training/training" in p.as_posix().lower()]
    test_candidates = [p for p in raw_dir.rglob("images") if "test/test" in p.as_posix().lower()]
    if training_candidates and test_candidates:
        return training_candidates[0].parent, test_candidates[0].parent
    return None


def images_in(path: Path) -> list[Path]:
    """List image files inside a split-layout images directory."""
    return sorted([p for p in (path / "images").glob("*") if p.suffix.lower() in IMAGE_EXTS], key=sort_key)


def first_manuals_in(path: Path) -> list[Path]:
    """List observer1 manual masks inside a split-layout directory."""
    return sorted([p for p in (path / "1st_manual").glob("*") if p.suffix.lower() in IMAGE_EXTS], key=sort_key)


def fovs_in(path: Path) -> list[Path]:
    """List optional FOV masks inside a split-layout directory."""
    mask_dir = path / "mask"
    if not mask_dir.exists():
        return []
    return sorted([p for p in mask_dir.glob("*") if p.suffix.lower() in IMAGE_EXTS], key=sort_key)


def prepare_split_layout(raw_dir: Path, out_dir: Path, trainval_count: int, val_count: int) -> pd.DataFrame | None:
    """Prepare CHASE when the raw data already has training/test subfolders."""
    dirs = split_layout_dirs(raw_dir)
    if dirs is None:
        return None
    train_parent, test_parent = dirs
    train_images = images_in(train_parent)
    train_masks = first_manuals_in(train_parent)
    train_fovs = fovs_in(train_parent)
    test_images = images_in(test_parent)
    test_masks = first_manuals_in(test_parent)
    test_fovs = fovs_in(test_parent)
    if len(train_images) < trainval_count or len(train_masks) < trainval_count:
        raise ValueError(f"Expected at least {trainval_count} CHASE_DB1 training images/masks in Kaggle split layout.")
    if len(test_images) == 0 or len(test_images) != len(test_masks):
        raise ValueError("Kaggle split layout test images and observer1 masks are missing or mismatched.")

    rows: list[dict] = []
    paired_train = list(zip(train_images[:trainval_count], train_masks[:trainval_count]))
    train_pairs = paired_train[: trainval_count - val_count]
    val_pairs = paired_train[trainval_count - val_count :]
    for split, pairs in [("train", train_pairs), ("val", val_pairs)]:
        for i, (image_path, mask_path) in enumerate(pairs):
            global_index = train_images.index(image_path)
            fov = train_fovs[global_index] if global_index < len(train_fovs) else None
            image_id = f"CHASE_DB1_{split}_{numeric_key(image_path):02d}"
            rows.append(process_record(split, image_path, mask_path, out_dir, fov, image_id=image_id))
    for i, (image_path, mask_path) in enumerate(zip(test_images, test_masks)):
        fov = test_fovs[i] if i < len(test_fovs) else None
        image_id = f"CHASE_DB1_test_{numeric_key(image_path):02d}"
        rows.append(process_record("test", image_path, mask_path, out_dir, fov, image_id=image_id))
    return pd.DataFrame(rows)


def main() -> None:
    """Prepare CHASE_DB1 and write processed files, split lists, and summary CSV."""
    args = parse_args()
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    if not raw_dir.exists():
        raise FileNotFoundError(f"CHASE_DB1 raw_dir does not exist: {raw_dir}")
    summary = prepare_split_layout(raw_dir, out_dir, args.trainval_count, args.val_count)
    if summary is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        summary.to_csv(out_dir / "dataset_summary.csv", index=False)
        split_dir = out_dir / "splits"
        split_dir.mkdir(parents=True, exist_ok=True)
        for split in ["train", "val", "test"]:
            ids = summary.loc[summary["split"] == split, "image_id"].tolist()
            (split_dir / f"{split}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
        print("Prepared CHASE_DB1 from Kaggle split layout using observer1 masks as ground truth.")
        print(f"Summary: {out_dir / 'dataset_summary.csv'}")
        return
    images = candidate_images(raw_dir)
    masks = candidate_masks(raw_dir, observer=1)
    if len(images) != 28:
        raise ValueError(f"Expected CHASE_DB1 28 images, found {len(images)}. Check raw directory and file names.")
    if len(masks) < 28:
        raise ValueError(f"Expected at least 28 observer1 masks, found {len(masks)}.")

    trainval = images[: args.trainval_count]
    train = trainval[: args.trainval_count - args.val_count]
    val = trainval[args.trainval_count - args.val_count :]
    test = images[args.trainval_count :]

    rows: list[dict] = []
    for split, items in [("train", train), ("val", val), ("test", test)]:
        for image_path in items:
            rows.append(process_record(split, image_path, find_mask(masks, image_key(image_path)), out_dir))

    summary = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_dir / "dataset_summary.csv", index=False)
    split_dir = out_dir / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    for split in ["train", "val", "test"]:
        ids = summary.loc[summary["split"] == split, "image_id"].tolist()
        (split_dir / f"{split}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    print("Prepared CHASE_DB1 using observer1 masks as ground truth.")
    print(f"Summary: {out_dir / 'dataset_summary.csv'}")


if __name__ == "__main__":
    main()
