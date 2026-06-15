#!/usr/bin/env python
"""Generate report figures from training logs, curves, and predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import pandas as pd

from src.utils.io import ensure_dir
from src.utils.visualization import save_qualitative_panel


def parse_args() -> argparse.Namespace:
    """Parse figure-generation arguments."""
    parser = argparse.ArgumentParser(description="Generate report figures from saved experiment outputs.")
    parser.add_argument("--outputs_dir", default="outputs", help="Outputs directory.")
    parser.add_argument("--save_dir", default="outputs/figures", help="Figure output directory.")
    return parser.parse_args()


def is_formal(metrics_path: Path) -> bool:
    """Return whether a metrics file belongs to a formal non-synthetic run."""
    try:
        df = pd.read_csv(metrics_path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return False
    if df.empty:
        return False
    row = df.iloc[0]
    exp = str(row.get("experiment", "")).lower()
    return not bool(row.get("synthetic", False)) and "synthetic" not in exp and "quick" not in exp


def plot_training_curves(outputs_dir: Path, save_dir: Path) -> None:
    """Plot validation Dice curves for all formal training runs."""
    logs = sorted((outputs_dir / "logs").glob("*/training_log.csv"))
    if not logs:
        print("No training logs found; skip training curve figure.")
        return
    plt.figure(figsize=(8, 5))
    plotted = False
    for log in logs:
        exp = log.parent.name
        if "synthetic" in exp.lower() or "quick" in exp.lower():
            continue
        df = pd.read_csv(log)
        if df.empty or "val_dice" not in df:
            continue
        plt.plot(df["epoch"], df["val_dice"], label=f"{exp} val Dice")
        plotted = True
    if not plotted:
        plt.close()
        print("Only quick/synthetic logs found; skip formal training curve figure.")
        return
    plt.xlabel("Epoch")
    plt.ylabel("Dice")
    plt.legend()
    plt.tight_layout()
    ensure_dir(save_dir)
    plt.savefig(save_dir / "training_curves.png", dpi=300)
    plt.close()


def plot_curves(outputs_dir: Path, save_dir: Path) -> None:
    """Plot ROC and PR curves for formal evaluation runs."""
    curve_specs = [
        ("roc_curve.csv", "fpr", "tpr", "False Positive Rate", "True Positive Rate", "roc_curve.png"),
        ("pr_curve.csv", "recall", "precision", "Recall", "Precision", "pr_curve.png"),
    ]
    for filename, xcol, ycol, xlabel, ylabel, out_name in curve_specs:
        plt.figure(figsize=(5, 5))
        plotted = False
        for path in sorted((outputs_dir / "predictions").glob(f"*/*/{filename}")):
            metrics_path = path.parent / "metrics.csv"
            if not is_formal(metrics_path):
                continue
            df = pd.read_csv(path)
            if df.empty or xcol not in df or ycol not in df:
                continue
            plt.plot(df[xcol], df[ycol], label=path.parents[1].name)
            plotted = True
        if plotted:
            plt.xlabel(xlabel)
            plt.ylabel(ylabel)
            plt.legend()
            plt.tight_layout()
            plt.savefig(save_dir / out_name, dpi=300)
        else:
            print(f"No formal {filename} found; skip {out_name}.")
        plt.close()


def read_rgb(path: Path):
    """Read an RGB image for qualitative figure assembly."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def make_qualitative(outputs_dir: Path, save_dir: Path) -> None:
    """Create qualitative panels from saved prediction artifacts."""
    made_any = False
    for pred_dir in sorted((outputs_dir / "predictions").glob("*/*")):
        metrics_path = pred_dir / "metrics.csv"
        if not is_formal(metrics_path):
            continue
        metrics = pd.read_csv(metrics_path).iloc[0]
        dataset = str(metrics.get("dataset", pred_dir.parent.name)).lower()
        records = []
        for binary_path in sorted((pred_dir / "binary").glob("*.png"))[:4]:
            image_id = binary_path.stem
            image = read_rgb(pred_dir / "original" / f"{image_id}.png")
            gt = cv2.imread(str(pred_dir / "ground_truth" / f"{image_id}.png"), cv2.IMREAD_GRAYSCALE)
            pred = cv2.imread(str(binary_path), cv2.IMREAD_GRAYSCALE)
            err = read_rgb(pred_dir / "error" / f"{image_id}.png")
            if image is None or gt is None or pred is None or err is None:
                continue
            records.append({"image": image, "gt": gt, "pred": pred, "error": err})
        if records:
            save_qualitative_panel(records, save_dir / f"qualitative_{dataset}.png")
            made_any = True
    if not made_any:
        print("No formal prediction artifacts found; skip qualitative figures.")


def plot_ablation(outputs_dir: Path, save_dir: Path) -> None:
    """Plot Dice values from the ablation results table when available."""
    table = outputs_dir / "tables" / "ablation_results.csv"
    if not table.exists():
        print("No ablation_results.csv found; skip ablation bar chart.")
        return
    df = pd.read_csv(table)
    if df.empty or "dice" not in df:
        print("Ablation table is empty; skip ablation bar chart.")
        return
    labels = df["ablation_type"].astype(str) + ":" + df["ablation_setting"].astype(str)
    plt.figure(figsize=(max(6, len(df) * 1.2), 4))
    plt.bar(labels, df["dice"].astype(float))
    plt.ylabel("Dice")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(save_dir / "ablation_bar_dice.png", dpi=300)
    plt.close()


def main() -> None:
    """Generate all standard figures used by the report."""
    args = parse_args()
    outputs_dir = Path(args.outputs_dir)
    save_dir = Path(args.save_dir)
    ensure_dir(save_dir)
    plot_training_curves(outputs_dir, save_dir)
    plot_curves(outputs_dir, save_dir)
    make_qualitative(outputs_dir, save_dir)
    plot_ablation(outputs_dir, save_dir)


if __name__ == "__main__":
    main()
