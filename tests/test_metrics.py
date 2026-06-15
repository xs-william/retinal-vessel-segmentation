"""Unit tests for segmentation metric edge cases and FOV masking."""

import math

import numpy as np

from src.metrics import compute_metrics, confusion_counts, probability_metrics


def test_confusion_and_overlap_metrics():
    """Verify confusion counts and overlap metrics on a hand-computable example."""
    target = np.array([[1, 1, 0, 0]], dtype=np.float32)
    prob = np.array([[0.9, 0.1, 0.8, 0.2]], dtype=np.float32)
    counts = confusion_counts(prob, target, threshold=0.5)
    assert counts == {"tp": 1, "fp": 1, "tn": 1, "fn": 1}

    metrics = compute_metrics(prob, target, threshold=0.5)
    assert metrics["dice"] == 0.5
    assert math.isclose(metrics["iou"], 1 / 3)
    assert metrics["sensitivity"] == 0.5
    assert metrics["specificity"] == 0.5
    assert metrics["accuracy"] == 0.5
    assert metrics["precision"] == 0.5


def test_fov_mask_restricts_region():
    """Ensure metrics ignore pixels outside the supplied FOV mask."""
    target = np.array([[1, 1, 0, 0]], dtype=np.float32)
    prob = np.array([[0.9, 0.1, 0.8, 0.2]], dtype=np.float32)
    fov = np.array([[1, 1, 1, 0]], dtype=np.float32)
    counts = confusion_counts(prob, target, threshold=0.5, fov_mask=fov)
    assert counts == {"tp": 1, "fp": 1, "tn": 0, "fn": 1}


def test_probability_metrics_single_class_do_not_crash():
    """Single-class targets should return NaN AUC/AUPR instead of raising."""
    target = np.zeros((4,), dtype=np.float32)
    prob = np.zeros((4,), dtype=np.float32)
    out = probability_metrics(prob, target)
    assert math.isnan(out["auc"])
    assert math.isnan(out["aupr"])
