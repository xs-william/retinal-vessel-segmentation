#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"

if [[ ! -f "data/processed/DRIVE/dataset_summary.csv" ]]; then
  echo "[run_all] Missing data/processed/DRIVE/dataset_summary.csv"
  echo "[run_all] Run: python scripts/prepare_drive.py --raw_dir data/raw/DRIVE --out_dir data/processed/DRIVE"
  exit 1
fi
if [[ ! -f "data/processed/CHASE_DB1/dataset_summary.csv" ]]; then
  echo "[run_all] Missing data/processed/CHASE_DB1/dataset_summary.csv"
  echo "[run_all] Run: python scripts/prepare_chase.py --raw_dir data/raw/CHASE_DB1 --out_dir data/processed/CHASE_DB1"
  exit 1
fi

echo "[1/12] Check DRIVE dataset"
"${PYTHON_BIN}" scripts/check_dataset.py --summary_csv data/processed/DRIVE/dataset_summary.csv

echo "[2/12] Check CHASE_DB1 dataset"
"${PYTHON_BIN}" scripts/check_dataset.py --summary_csv data/processed/CHASE_DB1/dataset_summary.csv

echo "[3/12] Classical baseline on CHASE_DB1 test"
"${PYTHON_BIN}" -m src.evaluate --config configs/chase_classical.yaml --split test

echo "[4/12] DRIVE U-Net train only; Kaggle DRIVE has no test vessel labels"
"${PYTHON_BIN}" -m src.train --config configs/drive_unet_gpu.yaml

echo "[5/12] DRIVE Attention U-Net train only; Kaggle DRIVE has no test vessel labels"
"${PYTHON_BIN}" -m src.train --config configs/drive_attention_unet_gpu.yaml

echo "[6/12] CHASE_DB1 U-Net"
"${PYTHON_BIN}" -m src.train --config configs/chase_unet_gpu.yaml
"${PYTHON_BIN}" -m src.evaluate --config configs/chase_unet_gpu.yaml --checkpoint outputs/checkpoints/chase_unet/best.pth --split test

echo "[7/12] CHASE_DB1 Attention U-Net"
"${PYTHON_BIN}" -m src.train --config configs/chase_attention_unet_gpu.yaml
"${PYTHON_BIN}" -m src.evaluate --config configs/chase_attention_unet_gpu.yaml --checkpoint outputs/checkpoints/chase_attention_unet/best.pth --split test

echo "[8/12] CHASE_DB1 loss ablation"
for cfg in configs/chase_unet_ablation_loss_bce.yaml; do
  exp="$("${PYTHON_BIN}" -c "import yaml; print(yaml.safe_load(open('${cfg}'))['experiment_name'])")"
  "${PYTHON_BIN}" -m src.train --config "${cfg}"
  "${PYTHON_BIN}" -m src.evaluate --config "${cfg}" --checkpoint "outputs/checkpoints/${exp}/best.pth" --split test
done

echo "[9/12] CHASE_DB1 preprocessing ablation"
cfg=configs/chase_unet_ablation_preprocess_rgb.yaml
exp="$("${PYTHON_BIN}" -c "import yaml; print(yaml.safe_load(open('${cfg}'))['experiment_name'])")"
"${PYTHON_BIN}" -m src.train --config "${cfg}"
"${PYTHON_BIN}" -m src.evaluate --config "${cfg}" --checkpoint "outputs/checkpoints/${exp}/best.pth" --split test

echo "[10/12] CHASE_DB1 augmentation ablation"
cfg=configs/chase_unet_ablation_no_aug.yaml
exp="$("${PYTHON_BIN}" -c "import yaml; print(yaml.safe_load(open('${cfg}'))['experiment_name'])")"
"${PYTHON_BIN}" -m src.train --config "${cfg}"
"${PYTHON_BIN}" -m src.evaluate --config "${cfg}" --checkpoint "outputs/checkpoints/${exp}/best.pth" --split test

echo "[11/12] DRIVE to CHASE_DB1 cross-dataset evaluation"
"${PYTHON_BIN}" -m src.evaluate --config configs/cross_drive_to_chase.yaml --checkpoint outputs/checkpoints/drive_unet/best.pth --split test

echo "[12/12] Make tables and figures"
"${PYTHON_BIN}" scripts/make_report_assets.py

echo "[run_all] Complete. Formal results are under outputs/."
