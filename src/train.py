"""Training entry point for U-Net style retinal vessel segmentation models."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .datasets import RetinalVesselDataset
from .losses import build_loss
from .metrics import compute_metrics
from .models import build_model
from .utils.device import amp_enabled, select_device
from .utils.io import copy_file, experiment_dirs, load_yaml, save_json, save_yaml
from .utils.logging import CSVLogger
from .utils.seed import set_seed
from .utils.visualization import save_training_curve


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for a YAML-driven training run."""
    parser = argparse.ArgumentParser(description="Train retinal vessel segmentation model.")
    parser.add_argument("--config", required=True, help="YAML experiment config.")
    parser.add_argument("--device", default=None, help="Override device: auto, cuda, mps, cpu.")
    return parser.parse_args()


def cfg_input_size(cfg: dict):
    """Return the configured input size without imposing dataset-specific defaults."""
    return cfg.get("input_size")


def build_loader(cfg: dict, split: str, training: bool) -> DataLoader:
    """Build a DataLoader for one split using the shared dataset implementation."""
    dataset = RetinalVesselDataset(
        summary_csv=cfg["summary_csv"],
        split=split,
        input_size=cfg_input_size(cfg),
        input_mode=cfg.get("input_mode", "rgb"),
        augmentation=cfg.get("augmentation", {}),
        training=training,
        use_fov_mask=bool(cfg.get("use_fov_mask", True)),
    )
    return DataLoader(
        dataset,
        batch_size=int(cfg.get("batch_size", 1)),
        shuffle=training,
        num_workers=int(cfg.get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
    )


def optimizer_from_config(cfg: dict, model: torch.nn.Module) -> torch.optim.Optimizer:
    """Create the optimizer declared in the experiment config."""
    lr = float(cfg.get("learning_rate", 1e-3))
    wd = float(cfg.get("weight_decay", 0.0))
    name = str(cfg.get("optimizer", "adamw")).lower()
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    raise ValueError(f"Unsupported optimizer '{cfg.get('optimizer')}'.")


def collect_val_metrics(model, loader, loss_fn, device, use_fov: bool) -> tuple[float, dict[str, float]]:
    """Evaluate validation loss and metrics without updating model weights."""
    model.eval()
    losses = []
    probs_all, masks_all, fovs_all = [], [], []
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            fovs = batch["fov"].to(device)
            logits = model(images)
            loss = loss_fn(logits, masks)
            losses.append(float(loss.detach().cpu()))
            probs_all.append(torch.sigmoid(logits).detach().cpu().numpy())
            masks_all.append(masks.detach().cpu().numpy())
            fovs_all.append(fovs.detach().cpu().numpy())
    probs = np.concatenate(probs_all, axis=0)
    masks = np.concatenate(masks_all, axis=0)
    fovs = np.concatenate(fovs_all, axis=0) if use_fov else None
    metrics = compute_metrics(probs, masks, threshold=0.5, fov_mask=fovs)
    return float(np.mean(losses)), metrics


def main() -> None:
    """Run training, validation-based checkpointing, logging, and curve export."""
    args = parse_args()
    cfg = load_yaml(args.config)
    cfg["experiment_name"] = cfg.get("experiment_name") or Path(args.config).stem
    if str(cfg.get("model", "")).lower() == "classical":
        raise ValueError("Classical baseline does not train. Use src.evaluate with configs/drive_classical.yaml.")
    set_seed(int(cfg.get("seed", 2026)))
    device = select_device(args.device or cfg.get("device", "auto"))
    use_amp = amp_enabled(device, bool(cfg.get("mixed_precision", False)))
    dirs = experiment_dirs(cfg.get("output_dir", "outputs"), cfg["experiment_name"])
    save_yaml(cfg, dirs["logs"] / "config.yaml")
    copy_file(args.config, dirs["checkpoints"] / "config.yaml")

    train_loader = build_loader(cfg, cfg.get("train_split", "train"), training=True)
    val_loader = build_loader(cfg, cfg.get("val_split", "val"), training=False)
    model = build_model(
        cfg.get("model", "unet"),
        in_channels=int(cfg.get("in_channels", 3)),
        out_channels=int(cfg.get("out_channels", 1)),
        base_channels=int(cfg.get("base_channels", 32)),
    ).to(device)
    loss_fn = build_loss(cfg.get("loss", "bce_dice")).to(device)
    optimizer = optimizer_from_config(cfg, model)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    logger = CSVLogger(dirs["logs"] / "training_log.csv")

    best_dice = -1.0
    best_metrics: dict[str, float] = {}
    patience = int(cfg.get("early_stopping_patience", 20))
    patience_count = 0
    epochs = int(cfg.get("epochs", 1))
    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{epochs}", leave=False)
        for batch in pbar:
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(images)
                loss = loss_fn(logits, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_losses.append(float(loss.detach().cpu()))
            pbar.set_postfix(loss=f"{train_losses[-1]:.4f}")

        val_loss, val_metrics = collect_val_metrics(model, val_loader, loss_fn, device, bool(cfg.get("use_fov_mask", True)))
        lr = optimizer.param_groups[0]["lr"]
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "val_loss": val_loss,
            "val_dice": val_metrics["dice"],
            "val_iou": val_metrics["iou"],
            "val_auc": val_metrics["auc"],
            "learning_rate": lr,
        }
        logger.log(row)

        if float(val_metrics["dice"]) > best_dice:
            best_dice = float(val_metrics["dice"])
            best_metrics = {k: float(v) for k, v in val_metrics.items() if isinstance(v, (int, float, np.integer, np.floating))}
            best_metrics.update({"epoch": epoch, "val_loss": val_loss})
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "config": cfg,
                    "best_metrics": best_metrics,
                },
                dirs["checkpoints"] / "best.pth",
            )
            patience_count = 0
        else:
            patience_count += 1
            if patience > 0 and patience_count >= patience:
                print(f"Early stopping at epoch {epoch}. Best val Dice={best_dice:.4f}")
                break

    save_json(best_metrics, dirs["logs"] / "best_metrics.json")
    save_training_curve(dirs["logs"] / "training_log.csv", dirs["figures"] / "training_curve.png")
    print(f"Training finished. Best checkpoint: {dirs['checkpoints'] / 'best.pth'}")


if __name__ == "__main__":
    main()
