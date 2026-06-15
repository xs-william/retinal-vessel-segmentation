"""Evaluation entry point for trained models and the classical baseline."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .datasets import RetinalVesselDataset
from .metrics import best_dice_threshold, compute_metrics, curve_data
from .models import build_model
from .models.classical import classical_predict
from .postprocess import apply_postprocess
from .utils.device import select_device
from .utils.io import ensure_dir, experiment_dirs, load_yaml, save_yaml
from .utils.seed import set_seed
from .utils.visualization import error_map, mask_to_uint8, overlay_mask, save_image


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate retinal vessel segmentation model.")
    parser.add_argument("--config", required=True, help="YAML experiment config.")
    parser.add_argument("--checkpoint", default=None, help="Model checkpoint. Defaults to outputs/checkpoints/<experiment>/best.pth.")
    parser.add_argument("--split", default=None, help="Split to evaluate. Defaults to config test_split.")
    parser.add_argument("--device", default=None, help="Override device: auto, cuda, mps, cpu.")
    return parser.parse_args()


def make_loader(summary_csv: str, cfg: dict, split: str) -> DataLoader:
    """Create a non-shuffled evaluation DataLoader for a specific split."""
    dataset = RetinalVesselDataset(
        summary_csv=summary_csv,
        split=split,
        input_size=cfg.get("input_size"),
        input_mode=cfg.get("input_mode", "rgb"),
        augmentation={},
        training=False,
        use_fov_mask=bool(cfg.get("use_fov_mask", True)),
    )
    return DataLoader(dataset, batch_size=int(cfg.get("batch_size", 1)), shuffle=False, num_workers=int(cfg.get("num_workers", 0)))


def load_trainable_model(cfg: dict, checkpoint: str | Path, device: torch.device) -> torch.nn.Module:
    """Build a trainable model and restore weights from a checkpoint."""
    model = build_model(
        cfg.get("model", "unet"),
        in_channels=int(cfg.get("in_channels", 3)),
        out_channels=int(cfg.get("out_channels", 1)),
        base_channels=int(cfg.get("base_channels", 32)),
    ).to(device)
    ckpt = torch.load(checkpoint, map_location=device)
    state = ckpt.get("model_state", ckpt)
    model.load_state_dict(state)
    model.eval()
    return model


def infer_batch(model, batch: dict, device: torch.device) -> np.ndarray:
    """Run a model in inference mode and return sigmoid probabilities."""
    with torch.no_grad():
        images = batch["image"].to(device)
        logits = model(images)
        return torch.sigmoid(logits).detach().cpu().numpy()


def choose_threshold(cfg: dict, model, device: torch.device, out_dir: Path) -> float:
    """Choose an evaluation threshold using only fixed or validation-set rules."""
    strategy = str(cfg.get("threshold_strategy", "fixed_0.5")).lower()
    if strategy in {"fixed", "fixed_0.5", "0.5"}:
        return 0.5
    threshold_summary = cfg.get("threshold_summary_csv", cfg["summary_csv"])
    loader = make_loader(threshold_summary, cfg, cfg.get("val_split", "val"))
    probs_all, masks_all, fovs_all = [], [], []
    for batch in tqdm(loader, desc="threshold selection", leave=False):
        if str(cfg.get("model", "")).lower() == "classical":
            probs = []
            for image in batch["image"].numpy():
                prob, _ = classical_predict(image, cfg.get("classical", {}))
                probs.append(prob[None, :, :])
            prob_np = np.stack(probs, axis=0)
        else:
            prob_np = infer_batch(model, batch, device)
        probs_all.append(prob_np)
        masks_all.append(batch["mask"].numpy())
        fovs_all.append(batch["fov"].numpy())
    probs = np.concatenate(probs_all, axis=0)
    masks = np.concatenate(masks_all, axis=0)
    fovs = np.concatenate(fovs_all, axis=0) if cfg.get("use_fov_mask", True) else None
    threshold, rows = best_dice_threshold(probs, masks, fovs)
    df = pd.DataFrame(rows)
    df["strategy"] = strategy
    df["threshold_source_summary_csv"] = threshold_summary
    df.to_csv(out_dir / "threshold_selection.csv", index=False)
    return threshold


def read_original_rgb(path: str, target_hw: tuple[int, int]) -> np.ndarray:
    """Load the original RGB image and resize it to the prediction shape if needed."""
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read original image: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    if img.shape[:2] != target_hw:
        img = cv2.resize(img, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_LINEAR)
    return img


def save_prediction_artifacts(base_dir: Path, image_id: str, image_rgb: np.ndarray, prob: np.ndarray, binary: np.ndarray, gt: np.ndarray, fov: np.ndarray) -> None:
    """Save probability, binary, overlay, error, original, and ground-truth images."""
    for name in ["probability", "binary", "overlay", "error", "original", "ground_truth"]:
        ensure_dir(base_dir / name)
    np.save(base_dir / "probability" / f"{image_id}.npy", prob.astype(np.float32))
    save_image(base_dir / "probability" / f"{image_id}.png", prob)
    save_image(base_dir / "binary" / f"{image_id}.png", mask_to_uint8(binary))
    save_image(base_dir / "original" / f"{image_id}.png", image_rgb)
    save_image(base_dir / "ground_truth" / f"{image_id}.png", mask_to_uint8(gt))
    save_image(base_dir / "overlay" / f"{image_id}.png", overlay_mask(image_rgb, binary))
    save_image(base_dir / "error" / f"{image_id}.png", error_map(binary, gt, fov))


def main() -> None:
    """Evaluate one split and write metrics, curves, and visualization artifacts."""
    args = parse_args()
    cfg = load_yaml(args.config)
    cfg["experiment_name"] = cfg.get("experiment_name") or Path(args.config).stem
    set_seed(int(cfg.get("seed", 2026)))
    split = args.split or cfg.get("test_split", "test")
    device = select_device(args.device or cfg.get("device", "auto"))
    dirs = experiment_dirs(cfg.get("output_dir", "outputs"), cfg["experiment_name"])
    pred_dir = dirs["predictions"] / split
    ensure_dir(pred_dir)
    save_yaml(cfg, pred_dir / "config.yaml")

    model_name = str(cfg.get("model", "unet")).lower()
    model = None
    checkpoint_path = args.checkpoint
    if model_name != "classical":
        if checkpoint_path is None:
            checkpoint_path = dirs["checkpoints"] / "best.pth"
        if not Path(checkpoint_path).exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        model = load_trainable_model(cfg, checkpoint_path, device)

    threshold = choose_threshold(cfg, model, device, pred_dir)
    loader = make_loader(cfg["summary_csv"], cfg, split)
    per_image_rows = []
    probs_all, masks_all, fovs_all = [], [], []

    for batch in tqdm(loader, desc=f"evaluate {split}"):
        if model_name == "classical":
            prob_list = []
            for image in batch["image"].numpy():
                prob, _ = classical_predict(image, cfg.get("classical", {}))
                prob_list.append(prob[None, :, :])
            probs_np = np.stack(prob_list, axis=0)
        else:
            probs_np = infer_batch(model, batch, device)

        masks_np = batch["mask"].numpy()
        fovs_np = batch["fov"].numpy()
        for i, image_id in enumerate(batch["image_id"]):
            prob = np.squeeze(probs_np[i])
            gt = np.squeeze(masks_np[i])
            fov = np.squeeze(fovs_np[i])
            binary = (prob >= threshold).astype(np.float32)
            binary = apply_postprocess(binary, cfg.get("postprocess", {"enabled": False}))
            metrics = compute_metrics(prob, gt, threshold=threshold, fov_mask=fov if cfg.get("use_fov_mask", True) else None)
            row = {
                "image_id": image_id,
                "experiment": cfg["experiment_name"],
                "dataset": cfg.get("dataset", ""),
                "split": split,
                "method": cfg.get("model", ""),
                "input_mode": cfg.get("input_mode", ""),
                "loss": cfg.get("loss", ""),
                "threshold": threshold,
                "checkpoint": str(checkpoint_path or ""),
                "synthetic": bool(cfg.get("synthetic", False) or str(cfg.get("dataset", "")).lower() == "synthetic"),
                **metrics,
            }
            per_image_rows.append(row)
            target_hw = prob.shape
            image_rgb = read_original_rgb(batch["image_path"][i], target_hw)
            save_prediction_artifacts(pred_dir, image_id, image_rgb, prob, binary, gt, fov)

        probs_all.append(probs_np)
        masks_all.append(masks_np)
        fovs_all.append(fovs_np)

    per_df = pd.DataFrame(per_image_rows)
    per_df.to_csv(pred_dir / "per_image_metrics.csv", index=False)
    metric_cols = ["dice", "iou", "sensitivity", "recall", "specificity", "accuracy", "precision", "auc", "aupr", "tp", "fp", "tn", "fn"]
    mean_row = {col: float(np.nanmean(per_df[col].astype(float))) for col in metric_cols if col in per_df.columns}
    mean_row.update(
        {
            "experiment": cfg["experiment_name"],
            "dataset": cfg.get("dataset", ""),
            "train_dataset": cfg.get("train_dataset", cfg.get("dataset", "")),
            "test_dataset": cfg.get("test_dataset", cfg.get("dataset", "")),
            "split": split,
            "method": cfg.get("model", ""),
            "input_mode": cfg.get("input_mode", ""),
            "loss": cfg.get("loss", ""),
            "threshold": threshold,
            "threshold_strategy": cfg.get("threshold_strategy", "fixed_0.5"),
            "table_category": cfg.get("table_category", "main"),
            "ablation_type": cfg.get("ablation_type", ""),
            "ablation_setting": cfg.get("ablation_setting", ""),
            "checkpoint": str(checkpoint_path or ""),
            "synthetic": bool(cfg.get("synthetic", False) or str(cfg.get("dataset", "")).lower() == "synthetic"),
        }
    )
    metrics_df = pd.DataFrame([mean_row])
    metrics_df.to_csv(pred_dir / "metrics.csv", index=False)
    metrics_df.to_csv(dirs["tables"] / f"{cfg['experiment_name']}_{split}_metrics.csv", index=False)

    probs = np.concatenate(probs_all, axis=0)
    masks = np.concatenate(masks_all, axis=0)
    fovs = np.concatenate(fovs_all, axis=0) if cfg.get("use_fov_mask", True) else None
    roc, pr = curve_data(probs, masks, fovs)
    pd.DataFrame(roc).to_csv(pred_dir / "roc_curve.csv", index=False)
    pd.DataFrame(pr).to_csv(pred_dir / "pr_curve.csv", index=False)
    print(f"Evaluation finished. Metrics: {pred_dir / 'metrics.csv'}")


if __name__ == "__main__":
    main()
