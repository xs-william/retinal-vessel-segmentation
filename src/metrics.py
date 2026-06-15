"""Evaluation metrics for binary retinal vessel segmentation."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve


EPS = 1e-7


def _to_numpy(x: Any) -> np.ndarray:
    """Convert tensors or array-like inputs to NumPy arrays."""
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x)


def _select_region(prob: Any, target: Any, fov_mask: Any | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Flatten probabilities and labels, optionally restricted to the FOV mask."""
    p = _to_numpy(prob).astype(np.float32).reshape(-1)
    y = (_to_numpy(target).astype(np.float32).reshape(-1) > 0.5).astype(np.uint8)
    if fov_mask is not None:
        region = _to_numpy(fov_mask).reshape(-1) > 0.5
        p = p[region]
        y = y[region]
    return p, y


def confusion_counts(prob: Any, target: Any, threshold: float = 0.5, fov_mask: Any | None = None) -> dict[str, int]:
    """Compute TP, FP, TN, and FN after thresholding probability outputs."""
    p, y = _select_region(prob, target, fov_mask)
    pred = (p >= threshold).astype(np.uint8)
    tp = int(np.logical_and(pred == 1, y == 1).sum())
    fp = int(np.logical_and(pred == 1, y == 0).sum())
    tn = int(np.logical_and(pred == 0, y == 0).sum())
    fn = int(np.logical_and(pred == 0, y == 1).sum())
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn}


def metrics_from_counts(counts: dict[str, int]) -> dict[str, float]:
    """Derive overlap and pixel-classification metrics from confusion counts."""
    tp, fp, tn, fn = counts["tp"], counts["fp"], counts["tn"], counts["fn"]
    dice = (2 * tp) / max(2 * tp + fp + fn, EPS)
    iou = tp / max(tp + fp + fn, EPS)
    sensitivity = tp / max(tp + fn, EPS)
    specificity = tn / max(tn + fp, EPS)
    accuracy = (tp + tn) / max(tp + tn + fp + fn, EPS)
    precision = tp / max(tp + fp, EPS)
    return {
        "dice": float(dice),
        "iou": float(iou),
        "sensitivity": float(sensitivity),
        "recall": float(sensitivity),
        "specificity": float(specificity),
        "accuracy": float(accuracy),
        "precision": float(precision),
    }


def probability_metrics(prob: Any, target: Any, fov_mask: Any | None = None) -> dict[str, float]:
    """Compute threshold-free AUC and AUPR, returning NaN for single-class labels."""
    p, y = _select_region(prob, target, fov_mask)
    if p.size == 0 or np.unique(y).size < 2:
        return {"auc": math.nan, "aupr": math.nan}
    return {
        "auc": float(roc_auc_score(y, p)),
        "aupr": float(average_precision_score(y, p)),
    }


def compute_metrics(prob: Any, target: Any, threshold: float = 0.5, fov_mask: Any | None = None) -> dict[str, float | int]:
    """Compute all configured metrics for one probability map or batch."""
    counts = confusion_counts(prob, target, threshold, fov_mask)
    out: dict[str, float | int] = {**counts, **metrics_from_counts(counts)}
    out.update(probability_metrics(prob, target, fov_mask))
    return out


def mean_metrics(rows: list[dict[str, float | int | str]]) -> dict[str, float]:
    """Average numeric metric fields across a list of per-image rows."""
    numeric_keys = [k for k in rows[0].keys() if isinstance(rows[0][k], (int, float, np.integer, np.floating))]
    out: dict[str, float] = {}
    for key in numeric_keys:
        values = np.asarray([row[key] for row in rows], dtype=np.float64)
        out[key] = float(np.nanmean(values)) if values.size else math.nan
    return out


def best_dice_threshold(prob: Any, target: Any, fov_mask: Any | None = None, thresholds: np.ndarray | None = None) -> tuple[float, list[dict[str, float]]]:
    """Select the threshold with highest Dice on validation data."""
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.95, 19)
    rows: list[dict[str, float]] = []
    best_t = 0.5
    best_dice = -1.0
    for t in thresholds:
        m = compute_metrics(prob, target, float(t), fov_mask)
        row = {"threshold": float(t), "dice": float(m["dice"]), "iou": float(m["iou"])}
        rows.append(row)
        if row["dice"] > best_dice:
            best_dice = row["dice"]
            best_t = float(t)
    return best_t, rows


def curve_data(prob: Any, target: Any, fov_mask: Any | None = None) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return ROC and precision-recall curve coordinates."""
    p, y = _select_region(prob, target, fov_mask)
    if p.size == 0 or np.unique(y).size < 2:
        return {"fpr": np.array([]), "tpr": np.array([])}, {"precision": np.array([]), "recall": np.array([])}
    fpr, tpr, _ = roc_curve(y, p)
    precision, recall, _ = precision_recall_curve(y, p)
    return {"fpr": fpr, "tpr": tpr}, {"precision": precision, "recall": recall}
