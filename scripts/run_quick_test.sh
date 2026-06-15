#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"

echo "[quick test] This script checks code execution only."
echo "[quick test] synthetic is not for report."

if [[ -f "data/processed/DRIVE/dataset_summary.csv" ]]; then
  CONFIG="configs/drive_unet_quick_test.yaml"
  echo "[quick test] Using real processed DRIVE data."
else
  CONFIG="configs/synthetic_quick_test.yaml"
  echo "[quick test] Real processed DRIVE data not found; generating data/processed/synthetic_quicktest."
  echo "[quick test] synthetic is not for report."
  "${PYTHON_BIN}" - <<'PY'
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

root = Path("data/processed/synthetic_quicktest")
rows = []
rng = np.random.default_rng(2026)
splits = ["train", "train", "val", "test"]
for idx, split in enumerate(splits):
    h, w = 128, 128
    image = np.zeros((h, w, 3), dtype=np.uint8)
    image[:] = np.array([35, 75, 45], dtype=np.uint8)
    mask = np.zeros((h, w), dtype=np.uint8)
    for _ in range(5):
        x1, y1 = rng.integers(5, w - 5), rng.integers(5, h - 5)
        x2, y2 = rng.integers(5, w - 5), rng.integers(5, h - 5)
        thickness = int(rng.integers(1, 3))
        cv2.line(mask, (int(x1), int(y1)), (int(x2), int(y2)), 255, thickness)
    image[:, :, 1] = np.clip(image[:, :, 1] + mask // 2 + rng.normal(0, 8, (h, w)), 0, 255).astype(np.uint8)
    fov = np.ones((h, w), dtype=np.uint8) * 255
    image_id = f"synthetic_{idx:02d}"
    image_path = root / "images" / split / f"{image_id}.png"
    mask_path = root / "masks" / split / f"{image_id}.png"
    fov_path = root / "fov_masks" / split / f"{image_id}.png"
    for p in [image_path, mask_path, fov_path]:
        p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(image_path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(mask_path), mask)
    cv2.imwrite(str(fov_path), fov)
    rows.append({
        "image_id": image_id,
        "dataset": "synthetic",
        "split": split,
        "image_path": image_path.as_posix(),
        "mask_path": mask_path.as_posix(),
        "fov_path": fov_path.as_posix(),
        "height": h,
        "width": w,
    })
pd.DataFrame(rows).to_csv(root / "dataset_summary.csv", index=False)
(root / "splits").mkdir(parents=True, exist_ok=True)
for split in sorted(set(splits)):
    ids = [r["image_id"] for r in rows if r["split"] == split]
    (root / "splits" / f"{split}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
print("Generated synthetic quick-test dataset. synthetic is not for report.")
PY
fi

"${PYTHON_BIN}" scripts/check_dataset.py --summary_csv "$("${PYTHON_BIN}" - <<PY
import yaml
print(yaml.safe_load(open("${CONFIG}"))["summary_csv"])
PY
)" --num_overlays 4
"${PYTHON_BIN}" -m src.train --config "${CONFIG}"
EXP="$("${PYTHON_BIN}" - <<PY
import yaml
print(yaml.safe_load(open("${CONFIG}"))["experiment_name"])
PY
)"
"${PYTHON_BIN}" -m src.evaluate --config "${CONFIG}" --checkpoint "outputs/checkpoints/${EXP}/best.pth" --split test
echo "[quick test] Complete. synthetic is not for report."

