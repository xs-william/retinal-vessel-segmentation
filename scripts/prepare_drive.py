#!/usr/bin/env python
"""Prepare DRIVE raw files into the unified processed dataset layout.

The script treats DRIVE ``mask`` folders as FOV masks and uses only manual
vessel annotations as segmentation labels.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".gif"}


def parse_args() -> argparse.Namespace:
    """Parse DRIVE preprocessing arguments."""
    parser = argparse.ArgumentParser(description="Prepare DRIVE into a unified processed layout.")
    parser.add_argument("--raw_dir", required=True, help="Raw DRIVE directory.")
    parser.add_argument("--out_dir", required=True, help="Processed output directory.")
    parser.add_argument("--val_count", type=int, default=4, help="Validation images from official training set.")
    parser.add_argument(
        "--allow_missing_test_labels",
        action="store_true",
        help="Allow preparing train/val only when the source lacks DRIVE test vessel annotations. FOV masks are never used as vessel labels.",
    )
    return parser.parse_args()


def image_key(path: Path) -> str:
    """Extract the numeric DRIVE image id used to pair images, labels, and FOVs."""
    match = re.search(r"(\d+)", path.stem)
    return match.group(1).zfill(2) if match else path.stem.lower()


def files_under(root: Path, words: tuple[str, ...] = ()) -> list[Path]:
    """Collect supported image files under a directory with optional path filters."""
    if not root.exists():
        return []
    files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    if words:
        lowered = [w.lower() for w in words]
        files = [p for p in files if all(w in str(p).lower() for w in lowered)]
    return sorted(files, key=lambda p: (image_key(p), str(p)))


def find_one(candidates: list[Path], key: str, label: str) -> Path:
    """Find exactly the first file matching one DRIVE numeric key."""
    matches = [p for p in candidates if image_key(p) == key]
    if not matches:
        raise FileNotFoundError(f"Could not find {label} for DRIVE image key {key}.")
    return matches[0]


def read_image(path: Path, grayscale: bool = False) -> np.ndarray:
    """Read DRIVE images and GIF masks with OpenCV/Pillow fallback."""
    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    arr = cv2.imread(str(path), flag)
    if arr is None and path.suffix.lower() == ".gif":
        mode = "L" if grayscale else "RGB"
        pil = Image.open(path).convert(mode)
        arr = np.asarray(pil)
        if not grayscale:
            arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    if arr is None:
        raise FileNotFoundError(f"Could not read {path}")
    return arr


def write_png(path: Path, arr: np.ndarray) -> None:
    """Write a processed image or mask as PNG."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), arr)


def process_record(dataset: str, split: str, image_path: Path, mask_path: Path, fov_path: Path | None, out_dir: Path) -> dict:
    """Convert one DRIVE sample into processed files and a summary row."""
    key = image_key(image_path)
    image_id = f"{dataset}_{key}"
    image = read_image(image_path, grayscale=False)
    mask = (read_image(mask_path, grayscale=True) > 127).astype(np.uint8) * 255
    if fov_path is not None and fov_path.exists():
        fov = (read_image(fov_path, grayscale=True) > 127).astype(np.uint8) * 255
    else:
        fov = np.ones(mask.shape, dtype=np.uint8) * 255
        print(f"[WARN] No FOV mask found for {image_id}; using full-image FOV.")
    if image.shape[:2] != mask.shape[:2]:
        raise ValueError(f"Image/mask size mismatch for {image_path.name}: {image.shape[:2]} vs {mask.shape[:2]}")
    if fov.shape[:2] != mask.shape[:2]:
        raise ValueError(f"FOV/mask size mismatch for {image_path.name}: {fov.shape[:2]} vs {mask.shape[:2]}")

    h, w = image.shape[:2]
    image_out = out_dir / "images" / split / f"{image_id}.png"
    mask_out = out_dir / "masks" / split / f"{image_id}.png"
    fov_out = out_dir / "fov_masks" / split / f"{image_id}.png"
    write_png(image_out, image)
    write_png(mask_out, mask)
    write_png(fov_out, fov)
    return {
        "image_id": image_id,
        "dataset": dataset,
        "split": split,
        "image_path": image_out.as_posix(),
        "mask_path": mask_out.as_posix(),
        "fov_path": fov_out.as_posix(),
        "height": h,
        "width": w,
    }


def main() -> None:
    """Prepare DRIVE train/val/test metadata, guarding against unlabeled test masks."""
    args = parse_args()
    raw_dir = Path(args.raw_dir)
    out_dir = Path(args.out_dir)
    if not raw_dir.exists():
        raise FileNotFoundError(f"DRIVE raw_dir does not exist: {raw_dir}")

    train_images = files_under(raw_dir / "training" / "images")
    test_images = files_under(raw_dir / "test" / "images")
    if not train_images:
        train_images = [p for p in files_under(raw_dir) if "training" in str(p).lower() and "images" in str(p).lower()]
    if not test_images:
        test_images = [p for p in files_under(raw_dir) if "test" in str(p).lower() and "images" in str(p).lower()]
    if len(train_images) != 20 or len(test_images) != 20:
        raise ValueError(f"Expected DRIVE 20 training and 20 test images, found {len(train_images)} training and {len(test_images)} test.")

    train_masks = files_under(raw_dir / "training" / "1st_manual")
    test_masks = files_under(raw_dir / "test" / "1st_manual")
    if not train_masks:
        train_masks = [p for p in files_under(raw_dir) if "training" in str(p).lower() and "manual" in str(p).lower()]
    if not test_masks:
        test_masks = [p for p in files_under(raw_dir) if "test" in str(p).lower() and "manual" in str(p).lower() and "2nd" not in str(p).lower()]
    if not test_masks and not args.allow_missing_test_labels:
        raise FileNotFoundError(
            "No DRIVE test vessel annotations found. The Kaggle dataset may include test FOV masks only, not vessel labels. "
            "Use --allow_missing_test_labels to prepare train/val only, or provide DRIVE test manual labels."
        )
    train_fovs = files_under(raw_dir / "training" / "mask")
    test_fovs = files_under(raw_dir / "test" / "mask")

    rows: list[dict] = []
    train_images = sorted(train_images, key=image_key)
    val_count = int(args.val_count)
    split_plan = [("train", p) for p in train_images[:-val_count]] + [("val", p) for p in train_images[-val_count:]]
    if test_masks:
        split_plan.extend(("test", p) for p in sorted(test_images, key=image_key))
    else:
        print("[WARN] DRIVE test vessel annotations are missing; test split will be empty. FOV masks are not vessel labels.")

    for split, image_path in split_plan:
        key = image_key(image_path)
        if split in {"train", "val"}:
            mask = find_one(train_masks, key, "training mask")
            fov_candidates = [p for p in train_fovs if image_key(p) == key]
        else:
            mask = find_one(test_masks, key, "test mask")
            fov_candidates = [p for p in test_fovs if image_key(p) == key]
        rows.append(process_record("DRIVE", split, image_path, mask, fov_candidates[0] if fov_candidates else None, out_dir))

    summary = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_dir / "dataset_summary.csv", index=False)
    split_dir = out_dir / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    for split in ["train", "val", "test"]:
        ids = summary.loc[summary["split"] == split, "image_id"].tolist()
        (split_dir / f"{split}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
    if not test_masks:
        (split_dir / "test_unlabeled.txt").write_text("\n".join(image_key(p) for p in sorted(test_images, key=image_key)) + "\n", encoding="utf-8")
    print(f"Prepared DRIVE: {len(summary)} samples -> {out_dir / 'dataset_summary.csv'}")


if __name__ == "__main__":
    main()
