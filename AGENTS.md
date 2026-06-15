# AGENTS.md

## 1. Role

You are acting as a careful research engineering assistant for a medical image analysis course project.

Your job is to help implement a reproducible retinal vessel segmentation project based on DRIVE and CHASE_DB1, then generate tables and figures that can be used in a paper-style experimental report.

Prioritize correctness, reproducibility, clean code, and no data leakage over model complexity.

---

## 2. Project context

This repository is for the course assignment topic:

**Retinal vessel segmentation / 眼底血管分割**

The expected final deliverables are:

1. Original source code;
2. Reproducible training and evaluation scripts;
3. Experimental result tables;
4. Qualitative figures;
5. A paper-style experimental report written by the student.

The student will write the final report. Your job is to produce reliable code, outputs, and implementation notes. Do not fabricate results or write unsupported claims.

---

## 3. Read these files first

Before doing any work, read:

1. `PROJECT_SPEC.md`
2. `DATA_CARD.md`
3. `EXPERIMENT_PLAN.md`
4. `CODEX_TASK_BREAKDOWN.md`
5. this `AGENTS.md`

If any file is missing, ask the user before proceeding.

---

## 4. Repository layout

Use this structure unless the existing repository already has a better compatible structure:

```text
retinal-vessel-segmentation/
  README.md
  AGENTS.md
  PROJECT_SPEC.md
  DATA_CARD.md
  EXPERIMENT_PLAN.md
  CODEX_TASK_BREAKDOWN.md
  requirements.txt
  .gitignore
  configs/
  data/
    README.md
  src/
    __init__.py
    datasets.py
    transforms.py
    metrics.py
    losses.py
    train.py
    evaluate.py
    predict.py
    models/
      __init__.py
      unet.py
      attention_unet.py
      classical.py
    utils/
      __init__.py
      seed.py
      io.py
      visualization.py
  scripts/
    check_dataset.py
    prepare_drive.py
    prepare_chase.py
    run_all_experiments.sh
    make_tables.py
    make_figures.py
  tests/
    test_metrics.py
    test_losses.py
  outputs/
    checkpoints/
    logs/
    predictions/
    figures/
    tables/
  report/
    outline.md
    references.bib
```

---

## 5. Engineering rules

### 5.1 General

- Use Python 3.10+.
- Use PyTorch for deep learning.
- Use NumPy, OpenCV or PIL, scikit-image, scikit-learn, pandas, matplotlib as needed.
- Do not use seaborn unless the user explicitly asks.
- Keep code modular and readable.
- Avoid notebooks as the primary implementation.
- Provide command-line interfaces for training, evaluation, and figure generation.

### 5.2 Paths

- Do not hard-code absolute paths.
- All paths should come from config files or CLI arguments.
- The repository must work after being moved to another machine.

### 5.3 Reproducibility

- Set random seeds for Python, NumPy, and PyTorch.
- Log config files with each run.
- Save training logs as CSV.
- Save best checkpoint according to validation Dice.
- Save test metrics as CSV.
- Use deterministic options where practical, but do not break performance unnecessarily.

### 5.4 Data safety

- Do not modify or delete raw data.
- Do not commit raw datasets.
- Write processed outputs to `data/processed/` or `outputs/`.
- If data is missing, create scripts and explain what path/data is expected instead of inventing files.

---

## 6. Medical image analysis rules

- This is a research/education project, not a clinical tool.
- Do not claim clinical deployment or diagnostic validity.
- Do not overstate performance.
- Always distinguish ground truth labels from predictions.
- If labels from multiple observers exist, state which observer is used as ground truth.

---

## 7. Data leakage rules

Strictly avoid leakage:

1. Test images must never be used for training.
2. Test images must never be used for validation.
3. Test labels must never be used for threshold selection.
4. Test results must not be used to tune hyperparameters repeatedly.
5. For patch training, patches from test images must never enter training.
6. For cross-dataset evaluation, target test labels must not influence training or threshold selection.

If a proposed implementation risks leakage, stop and explain the issue.

---

## 8. Model scope

Implement the following in order:

1. Classical image-processing baseline;
2. Standard U-Net;
3. Lightweight Attention U-Net or Residual U-Net.

Do not add many complex architectures unless the core pipeline is already working and validated.

---

## 9. Metrics

Implement and test:

- Dice / F1
- IoU
- Sensitivity / Recall
- Specificity
- Accuracy
- AUC
- AUPR

Rules:

- Dice, IoU, Sensitivity, Specificity, and Accuracy are threshold-based.
- AUC and AUPR are probability-based.
- Support optional FOV masks.
- Avoid division-by-zero errors.
- Include toy unit tests with known TP/FP/FN/TN values.

---

## 10. Visualization rules

Generate figures suitable for a paper-style report:

- original image;
- ground truth;
- prediction;
- error map;
- ROC curve;
- PR curve;
- ablation bar chart.

Save figures under `outputs/figures/` with at least 300 dpi when applicable.

Do not beautify figures in a way that hides failures. Failure cases are useful for the Discussion section.

---

## 11. Result integrity

Never fabricate metrics.

If training was not run because data or GPU is unavailable, say so clearly and leave scripts ready to run.

Generated result tables must be computed from saved predictions/logs, not manually invented.

---

## 12. Commands that should eventually work

```bash
python scripts/check_dataset.py --dataset DRIVE --data_root data/raw/DRIVE
python scripts/prepare_drive.py --raw_dir data/raw/DRIVE --out_dir data/processed/DRIVE
python scripts/prepare_chase.py --raw_dir data/raw/CHASE_DB1 --out_dir data/processed/CHASE_DB1

python -m src.train --config configs/drive_unet_clahe_bce_dice.yaml
python -m src.evaluate --config configs/drive_unet_clahe_bce_dice.yaml --checkpoint outputs/checkpoints/drive_unet_clahe_bce_dice/best.pth

python scripts/make_tables.py --outputs_dir outputs --save_dir outputs/tables
python scripts/make_figures.py --outputs_dir outputs --save_dir outputs/figures
```

If the exact command changes, update README.md and keep commands consistent.

---

## 13. Definition of done

A task is done only when:

1. Code is implemented;
2. It can be run with documented commands;
3. Basic checks or tests pass;
4. Outputs are saved to the expected location;
5. README or relevant docs are updated;
6. Any limitations are explicitly stated.

---

## 14. Communication style

When responding to the user:

- Summarize what changed;
- List files modified;
- Give exact commands to run;
- Mention tests/checks performed;
- Mention unresolved issues or assumptions.

Do not provide vague claims such as “everything should work” unless you actually ran the relevant commands.
