"""Small filesystem and serialization helpers shared across scripts."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import yaml


def repo_root() -> Path:
    """Return the repository root inferred from the current file location."""
    return Path(__file__).resolve().parents[2]


def as_path(path: str | Path) -> Path:
    """Normalize a string or Path-like object to ``Path``."""
    return Path(path)


def ensure_dir(path: str | Path) -> Path:
    """Create a directory and all parents if needed, then return it."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file as a dictionary, returning an empty dict for empty files."""
    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def save_yaml(data: dict[str, Any], path: str | Path) -> None:
    """Write a dictionary to YAML, creating the parent directory first."""
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)


def save_json(data: dict[str, Any], path: str | Path) -> None:
    """Write JSON with UTF-8 encoding and stable indentation."""
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def copy_file(src: str | Path, dst: str | Path) -> None:
    """Copy a file while preserving metadata and ensuring the destination exists."""
    dst = Path(dst)
    ensure_dir(dst.parent)
    shutil.copy2(src, dst)


def experiment_dirs(output_dir: str | Path, experiment_name: str) -> dict[str, Path]:
    """Create and return the standard output directories for one experiment."""
    root = Path(output_dir)
    dirs = {
        "checkpoints": root / "checkpoints" / experiment_name,
        "logs": root / "logs" / experiment_name,
        "predictions": root / "predictions" / experiment_name,
        "figures": root / "figures" / experiment_name,
        "tables": root / "tables",
    }
    for path in dirs.values():
        ensure_dir(path)
    return dirs
