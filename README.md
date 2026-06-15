# Retinal Vessel Segmentation

课程作业项目：作业2，眼底血管分割。项目题目为“基于 U-Net 及其轻量改进的眼底血管分割：在 DRIVE 与 CHASE_DB1 上的对比、消融与跨数据集泛化分析”。

本仓库实现 DRIVE 与 CHASE_DB1 的数据准备、数据检查、传统图像处理 baseline、U-Net、Attention U-Net、训练评估、预测、消融与跨数据集泛化汇总、论文图表生成。所有实验结果必须由脚本运行产生，不在文档中编造指标。

## Method Overview

- Classical baseline: green channel, CLAHE, Frangi/black-hat vessel enhancement, thresholding, optional small-component removal.
- U-Net: standard 2D encoder-decoder with skip connections, logits output.
- Attention U-Net: lightweight attention gates on skip features.
- Metrics: Dice/F1, IoU, Sensitivity/Recall, Specificity, Accuracy, Precision, AUC, AUPR, TP/FP/TN/FN. FOV mask is used when available.

## Project Structure

```text
configs/          YAML experiment configs
data/             raw and processed data location, not committed
src/              dataset, metrics, losses, models, train/evaluate/predict code
scripts/          data preparation, checks, experiment runners, table/figure builders
tests/            unit and smoke tests
outputs/          generated checkpoints, logs, predictions, tables, figures
report/           report template, editable report, references
```

## Environment

On the course server, use the existing environment:

```bash
conda activate deeplearning
pip install -r requirements.txt
```

Optional clean environment:

```bash
conda env create -f environment.yml
conda activate retinal-vessel
```

Device selection is automatic: CUDA GPU, then Apple MPS, then CPU. Mixed precision is enabled only when CUDA is available. You may override with `--device cpu`, `--device cuda`, or `--device mps`.

## Data

The real datasets used in this run were downloaded from the Kaggle links specified by the user:

- DRIVE Kaggle mirror: `https://www.kaggle.com/datasets/andrewmvd/drive-digital-retinal-images-for-vessel-extraction`
- CHASE_DB1 Kaggle mirror: `https://www.kaggle.com/datasets/rashasarhanalharthi/chase-db1`

Download with:

```bash
python scripts/download_kaggle_data.py
```

Reference official dataset pages are listed in `DATA_CARD.md`:

- DRIVE: `https://drive.grand-challenge.org/`
- CHASE_DB1: `https://blogs.kingston.ac.uk/retinal/chasedb1/`

Place downloaded and extracted data under:

```text
data/raw/DRIVE/
data/raw/CHASE_DB1/
```

Prepare processed data:

```bash
python scripts/prepare_drive.py \
  --raw_dir data/raw/kagglehub/datasets/andrewmvd/drive-digital-retinal-images-for-vessel-extraction/versions/1/DRIVE \
  --out_dir data/processed/DRIVE \
  --allow_missing_test_labels
python scripts/prepare_chase.py \
  --raw_dir data/raw/kagglehub/datasets/rashasarhanalharthi/chase-db1/versions/1 \
  --out_dir data/processed/CHASE_DB1
```

Check processed data:

```bash
python scripts/check_dataset.py --summary_csv data/processed/DRIVE/dataset_summary.csv
python scripts/check_dataset.py --summary_csv data/processed/CHASE_DB1/dataset_summary.csv
```

The downloaded DRIVE Kaggle mirror contains the 20 official training images with vessel labels, but its test folder contains images and FOV masks only, not test vessel ground truth. Therefore DRIVE is prepared as 16 train and 4 val for training and cross-dataset experiments; no DRIVE test metric is fabricated. CHASE_DB1 is prepared as 16 train, 4 val, and 8 test using observer1 as ground truth. CHASE_DB1 image sizes are read from files, not hard-coded.

## Quick Test

Run:

```bash
bash scripts/run_quick_test.sh
```

If real DRIVE processed data exists, the quick test uses `configs/drive_unet_quick_test.yaml`. Otherwise it generates `data/processed/synthetic_quicktest`; this synthetic result is only a smoke test and must not be used in the report.

## Training

```bash
python -m src.train --config configs/drive_unet_quick_test.yaml
python -m src.train --config configs/drive_unet_gpu.yaml
python -m src.train --config configs/drive_attention_unet_gpu.yaml
python -m src.train --config configs/chase_unet_gpu.yaml
python -m src.train --config configs/chase_unet_v2_fullres_bce.yaml
```

Checkpoints are saved under `outputs/checkpoints/<experiment>/best.pth`, selected by validation Dice.

## Evaluation

```bash
python -m src.evaluate --config configs/drive_unet_gpu.yaml --checkpoint outputs/checkpoints/drive_unet/best.pth --split test
python -m src.evaluate --config configs/drive_attention_unet_gpu.yaml --checkpoint outputs/checkpoints/drive_attention_unet/best.pth --split test
python -m src.evaluate --config configs/chase_unet_gpu.yaml --checkpoint outputs/checkpoints/chase_unet/best.pth --split test
python -m src.evaluate --config configs/chase_unet_v2_fullres_bce.yaml --checkpoint outputs/checkpoints/chase_unet_v2_fullres_bce/best.pth --split test
```

Classical baseline:

```bash
python -m src.evaluate --config configs/drive_classical.yaml --split test
```

Cross-dataset evaluation:

```bash
python -m src.evaluate --config configs/cross_drive_to_chase.yaml --checkpoint outputs/checkpoints/drive_unet/best.pth --split test
python -m src.evaluate --config configs/cross_chase_to_drive.yaml --checkpoint outputs/checkpoints/chase_unet/best.pth --split test
```

Evaluation outputs include `metrics.csv`, `per_image_metrics.csv`, `threshold_selection.csv` when validation thresholding is used, probability maps, binary masks, overlays, error maps, ROC data, and PR data.

## Report Assets

```bash
python scripts/make_tables.py
python scripts/make_figures.py
python scripts/make_report_assets.py
```

Main outputs:

```text
outputs/tables/main_results.csv
outputs/tables/ablation_results.csv
outputs/tables/generalization_results.csv
outputs/figures/training_curves.png
outputs/figures/roc_curve.png
outputs/figures/pr_curve.png
outputs/figures/qualitative_drive.png
outputs/figures/qualitative_chase_db1.png
```

If formal metrics are missing, table scripts generate empty templates and do not invent numbers.
Generated report-ready copies are also saved under `report/tables/` and `report/figures/`.

## Full Reproduction

After both real datasets are processed:

```bash
bash scripts/run_all_experiments.sh
```

This script stops if real processed DRIVE or CHASE_DB1 summaries are missing. It will not continue with synthetic data for formal experiments.

With the specified Kaggle DRIVE mirror, the script trains DRIVE models but skips DRIVE internal test evaluation because vessel labels for DRIVE test are absent. It still runs CHASE_DB1 test experiments and DRIVE to CHASE_DB1 cross-dataset evaluation.

The stronger retained run is `configs/chase_unet_v2_fullres_bce.yaml`: full CHASE_DB1 resolution `[960, 999]`, BCE loss, batch size 1, up to 200 epochs with validation-Dice early stopping. It is kept alongside the earlier 512-resolution runs for comparison.

## Notes

- Do not use the test set for training, validation, early stopping, threshold selection, hyperparameter choice, or repeated tuning.
- Do not fabricate results. Every report number must trace to `outputs/`.
- Synthetic quick-test results are for code checking only and must not be reported as formal results.
- Raw and processed data, checkpoints, predictions, and figures are ignored by Git.

## Final Submission

Recommended submission content:

- `src/`, `scripts/`, `configs/`, `tests/`
- `README.md`, `PROJECT_SPEC.md`, `DATA_CARD.md`, `EXPERIMENT_PLAN.md`
- `outputs/tables/` and selected `outputs/figures/` generated from real experiments
- `report/report.md` after manually filling real results and discussion
