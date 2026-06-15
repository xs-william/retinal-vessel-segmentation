"""Manual prediction entry point for individual images or folders."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from .datasets import preprocess_image
from .models import build_model
from .utils.device import select_device
from .utils.io import ensure_dir, load_yaml
from .utils.visualization import mask_to_uint8, overlay_mask, save_image


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for standalone prediction."""
    parser = argparse.ArgumentParser(description="Predict vessel masks for a single image or a folder.")
    parser.add_argument("--config", required=True, help="YAML config used for preprocessing and model shape.")
    parser.add_argument("--checkpoint", required=True, help="Model checkpoint.")
    parser.add_argument("--input", required=True, help="Input image path or directory.")
    parser.add_argument("--output_dir", default="outputs/predictions/manual_predict", help="Prediction output directory.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Binary threshold.")
    parser.add_argument("--device", default=None, help="Override device: auto, cuda, mps, cpu.")
    return parser.parse_args()


def iter_images(path: Path) -> list[Path]:
    """Return supported image files from one path or a recursive directory scan."""
    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
    if path.is_file():
        return [path]
    return sorted([p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in exts])


def read_rgb(path: Path) -> np.ndarray:
    """Read an input image as RGB."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read input image: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def resize_for_model(arr: np.ndarray, input_size) -> np.ndarray:
    """Resize an image to the configured model input size, if provided."""
    if input_size is None:
        return arr
    if isinstance(input_size, int):
        h, w = input_size, input_size
    else:
        h, w = int(input_size[0]), int(input_size[1])
    return cv2.resize(arr, (w, h), interpolation=cv2.INTER_LINEAR)


def main() -> None:
    """Load a checkpoint, predict vessels, and save probability/binary/overlay files."""
    args = parse_args()
    cfg = load_yaml(args.config)
    device = select_device(args.device or cfg.get("device", "auto"))
    model = build_model(
        cfg.get("model", "unet"),
        in_channels=int(cfg.get("in_channels", 3)),
        out_channels=int(cfg.get("out_channels", 1)),
        base_channels=int(cfg.get("base_channels", 32)),
    ).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt.get("model_state", ckpt))
    model.eval()

    out_dir = Path(args.output_dir)
    for sub in ["probability", "binary", "overlay"]:
        ensure_dir(out_dir / sub)
    for path in iter_images(Path(args.input)):
        rgb = read_rgb(path)
        model_rgb = resize_for_model(rgb, cfg.get("input_size"))
        image = preprocess_image(model_rgb, cfg.get("input_mode", "rgb"))
        tensor = torch.from_numpy(np.transpose(image.astype(np.float32), (2, 0, 1))[None]).to(device)
        with torch.no_grad():
            prob = torch.sigmoid(model(tensor)).detach().cpu().numpy()[0, 0]
        binary = (prob >= args.threshold).astype(np.float32)
        save_image(out_dir / "probability" / f"{path.stem}.png", prob)
        save_image(out_dir / "binary" / f"{path.stem}.png", mask_to_uint8(binary))
        save_image(out_dir / "overlay" / f"{path.stem}.png", overlay_mask(model_rgb, binary))
    print(f"Saved predictions to {out_dir}")


if __name__ == "__main__":
    main()
